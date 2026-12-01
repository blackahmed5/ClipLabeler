"""Lazy, validated inference service for registered Clip Labeler checkpoints."""

from collections import OrderedDict
import hashlib
import json
import math
import os
import threading
import time
from pathlib import Path

from .logging_adapter import get_logger
from .model_registry import (ACTION_CLASSES, ASSET_CLASSES, MODEL_REGISTRY,
                             YOLO_CLASSES, validate_class_map)
from .action_review import action_inference_enabled, action_inference_mode
from .taxonomy_fusion import load_taxonomy, map_model_label
from ..runtime_paths import model_root

logger = get_logger("AIPipeline")

try:
    import cv2
    import torch
    from torchvision import transforms
    from PIL import Image
except (ImportError, OSError) as exc:
    cv2 = torch = transforms = Image = None
    RUNTIME_IMPORT_ERROR = str(exc)
else:
    RUNTIME_IMPORT_ERROR = None


class Pipeline:
    """Shared model instances with strict class checks and bounded result caching."""

    _EXPECTED_MAPS = {"asset": ASSET_CLASSES, "action": ACTION_CLASSES}

    def __init__(self, tag_manager, config=None, cache_size=256):
        self.tag_manager = tag_manager
        self.config = config or {}
        ai = self.config.get("ai", {})
        cnn = ai.get("cnn", {})
        yolo = ai.get("yolo", {})
        self.paths = {
            "yolo": yolo.get("weights_path", MODEL_REGISTRY["yolo"].checkpoint),
            "asset": cnn.get("asset_model_path", MODEL_REGISTRY["asset"].checkpoint),
            "action": cnn.get("action_model_path", MODEL_REGISTRY["action"].checkpoint),
        }
        self.class_map_paths = {
            key: cnn.get(f"{key}_class_map_path", MODEL_REGISTRY[key].class_map)
            for key in ("asset", "action")
        }
        self.confidence_threshold = float(yolo.get("confidence_threshold", 0.25))
        self.action_sample_positions = tuple(
            max(0.0, min(1.0, float(value)))
            for value in ai.get("action", {}).get("sample_positions", [])
        )
        self.action_sample_interval_seconds = max(
            0.5, float(ai.get("action", {}).get("sample_interval_seconds", 4.0)))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if torch else "cpu"
        self._models = {}
        self._class_maps = {}
        self._model_signatures = {}
        self._transform = None
        self._prediction_cache = OrderedDict()
        self._cache_size = max(0, int(cache_size))
        self._model_errors = {}
        self._taxonomy_cache = None

    @staticmethod
    def _path(path):
        path = os.path.expandvars(os.path.expanduser(str(path)))
        return path if os.path.isabs(path) else str(model_root() / path)

    @staticmethod
    def _ordered_names(names):
        if isinstance(names, dict):
            try:
                return [str(names[index]) for index in range(len(names))]
            except (KeyError, TypeError):
                return []
        return [str(name) for name in names] if isinstance(names, (list, tuple)) else []

    @staticmethod
    def _file_signature(path):
        path = os.path.abspath(os.fspath(path))
        try:
            stat = os.stat(path)
            return path, stat.st_mtime_ns, stat.st_size
        except OSError:
            return path, None, None

    def _invalidate_predictions(self, model_id):
        for cache_key in list(self._prediction_cache):
            if cache_key and cache_key[0] == model_id:
                del self._prediction_cache[cache_key]

    def _taxonomy(self):
        if self._taxonomy_cache is None:
            self._taxonomy_cache = load_taxonomy()
        return self._taxonomy_cache

    @staticmethod
    def _frame_image_metadata(frame, *, source_path, source_identity,
                              frame_index=None, timestamp_seconds=None,
                              source_file_identity=None):
        """Describe the exact decoded BGR image used by vision inference."""
        if frame is None or not hasattr(frame, "shape") or len(frame.shape) < 2:
            raise ValueError("Frame metadata requires a decoded image")
        height, width = (int(frame.shape[0]), int(frame.shape[1]))
        channels = int(frame.shape[2]) if len(frame.shape) > 2 else 1
        pixel_sha256 = hashlib.sha256(frame.tobytes()).hexdigest()
        return {
            "media_type": "video_frame" if frame_index is not None else "image",
            "source_path": os.path.abspath(os.fspath(source_path)) if source_path else None,
            "source_identity": str(source_identity),
            "frame_index": int(frame_index) if frame_index is not None else None,
            "timestamp_seconds": float(timestamp_seconds) if timestamp_seconds is not None else None,
            "width": width, "height": height, "channels": channels,
            "dtype": str(getattr(frame, "dtype", "unknown")),
            "color_format": "BGR",
            "pixel_sha256": pixel_sha256,
            "source_file_identity": dict(source_file_identity or {}),
        }

    @staticmethod
    def _crop_image_metadata(crop, *, source_frame, detection_id, bbox):
        height, width = int(crop.shape[0]), int(crop.shape[1])
        channels = int(crop.shape[2]) if len(crop.shape) > 2 else 1
        return {
            "media_type": "yolo_detection_crop",
            "source_frame_identity": source_frame.get("source_identity"),
            "source_path": source_frame.get("source_path"),
            "frame_index": source_frame.get("frame_index"),
            "timestamp_seconds": source_frame.get("timestamp_seconds"),
            "parent_detection_id": detection_id,
            "parent_bbox_xyxy": [float(value) for value in bbox],
            "width": width, "height": height, "channels": channels,
            "dtype": str(getattr(crop, "dtype", "unknown")),
            "color_format": "BGR",
            "pixel_sha256": hashlib.sha256(crop.tobytes()).hexdigest(),
        }

    @property
    def yolo_model(self):
        path = self._path(self.paths["yolo"])
        signature = self._file_signature(path)
        if "yolo" in self._models and self._model_signatures.get("yolo") == signature:
            return self._models["yolo"]
        if "yolo" in self._models:
            self._invalidate_predictions("yolo")
            self._models.pop("yolo", None)
        self._model_signatures["yolo"] = signature
        try:
            from .yolo.yolo_model import YOLOModel
            wrapper = YOLOModel(path)
            if wrapper.model is None:
                self._model_errors["yolo"] = "checkpoint could not be loaded"
                self._models["yolo"] = None
            elif self._ordered_names(wrapper.model.names) != [YOLO_CLASSES[i] for i in range(32)]:
                self._model_errors["yolo"] = "checkpoint class names/order differ from the shipped 32-class definition"
                logger.error(self._model_errors["yolo"])
                wrapper.model = None
                wrapper.class_names = []
                self._models["yolo"] = None
            else:
                self._models["yolo"] = wrapper
                self._model_errors.pop("yolo", None)
        except (ImportError, OSError, RuntimeError) as exc:
            self._model_errors["yolo"] = str(exc)
            logger.error(f"YOLO is unavailable: {exc}")
            self._models["yolo"] = None
        return self._models["yolo"]

    def _read_class_map(self, key):
        path = self._path(self.class_map_paths[key])
        with open(path, encoding="utf-8-sig") as stream:
            mapping = json.load(stream)
        checked = validate_class_map(mapping, self._EXPECTED_MAPS[key])
        if not checked["valid"]:
            raise ValueError("Invalid class map: " + "; ".join(checked["errors"]))
        return checked["mapping"]

    def _load_cnn(self, key):
        checkpoint = self._path(self.paths[key])
        map_path = self._path(self.class_map_paths[key])
        if key == "action":
            spec = MODEL_REGISTRY["action"]
            if os.path.normcase(os.path.abspath(checkpoint)) == os.path.normcase(
                self._path(spec.checkpoint)
            ):
                checkpoint = str(spec.resolved_checkpoint())
            if os.path.normcase(os.path.abspath(map_path)) == os.path.normcase(
                self._path(spec.class_map)
            ):
                map_path = str(spec.resolved_class_map())
        action_mode = action_inference_mode(self.config)
        action_experimental = action_mode == "experimental_unvalidated"
        action_contract_confirmed = action_mode == "verified"
        signature = (self._file_signature(checkpoint), self._file_signature(map_path),
                    action_contract_confirmed, action_experimental)
        if key in self._models and self._model_signatures.get(key) == signature:
            return self._models[key]
        if key in self._models:
            self._invalidate_predictions(key)
            self._models.pop(key, None)
            self._class_maps.pop(key, None)
        self._model_signatures[key] = signature
        if key == "action" and not (action_contract_confirmed or action_experimental):
            self._model_errors[key] = (
                "Action CNN inference is explicitly disabled by ai.action.experimental_inference_enabled=false; "
                "enable experimental crop review or verify the crop input contract to proceed."
            )
            self._models[key] = None
            self._class_maps[key] = None
            return None
        if torch is None or transforms is None or Image is None:
            self._model_errors[key] = RUNTIME_IMPORT_ERROR or "PyTorch/torchvision/Pillow unavailable"
            self._models[key] = None
            self._class_maps[key] = None
            return None
        try:
            mapping = self._read_class_map(key)
            if not os.path.isfile(checkpoint) or os.path.getsize(checkpoint) == 0:
                raise FileNotFoundError(f"Checkpoint is missing or empty: {checkpoint}")
            from .cnn.cnn_model import create_pytorch_model
            model = create_pytorch_model(len(mapping))
            state = torch.load(checkpoint, map_location="cpu")
            if not isinstance(state, dict) or "fc.weight" not in state or "fc.bias" not in state:
                raise ValueError("Checkpoint is not a ResNet-18 state_dict with an fc output layer")
            output_count = int(state["fc.weight"].shape[0])
            if output_count != len(mapping) or int(state["fc.bias"].shape[0]) != len(mapping):
                raise ValueError(f"Checkpoint output layer has {output_count} classes; class map has {len(mapping)}")
            model.load_state_dict(state, strict=True)
            model.to(self.device)
            model.eval()
            self._models[key] = model
            self._class_maps[key] = {index: name for name, index in mapping.items()}
            self._model_errors.pop(key, None)
        except Exception as exc:
            self._models[key] = None
            self._class_maps[key] = None
            self._model_errors[key] = str(exc)
            logger.error(f"Could not load {key} classifier: {exc}", exception=True)
        return self._models[key]

    @property
    def asset_classifier(self):
        return self._load_cnn("asset")

    @property
    def action_classifier(self):
        return self._load_cnn("action")

    @property
    def asset_class_map(self):
        self._load_cnn("asset")
        return self._class_maps.get("asset")

    @property
    def action_class_map(self):
        self._load_cnn("action")
        return self._class_maps.get("action")

    @property
    def asset_classifier_map(self):
        return self.asset_class_map

    @property
    def transform(self):
        if self._transform is None and transforms is not None:
            # Match the validation/inference transform in cnn_model.py exactly.
            self._transform = transforms.Compose([
                transforms.Resize(256), transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225]),
            ])
        return self._transform

    @staticmethod
    def _image_cache_identity(image, source_identity=None):
        if isinstance(image, (str, os.PathLike)):
            identity = os.path.abspath(image)
        else:
            raw = image.tobytes() if hasattr(image, "tobytes") else bytes(image)
            image_hash = hashlib.sha256(raw).hexdigest()
            identity = f"{source_identity or 'frame'}:{image_hash}"
        return identity

    def detect_objects(self, image, source_identity=None, confidence_threshold=None,
                       raise_errors=False, source_image_metadata=None):
        """Cached frame detection. Input is an image path or decoded OpenCV BGR frame."""
        if image is None:
            raise ValueError("detect_objects expects an image path or decoded BGR frame, not None")
        if not isinstance(image, (str, os.PathLike)) and (
                not hasattr(image, "shape") or len(getattr(image, "shape", ())) < 2):
            raise TypeError("detect_objects expects an image path or decoded BGR frame")
        model = self.yolo_model
        if model is None:
            return []
        threshold = self.confidence_threshold if confidence_threshold is None else float(confidence_threshold)
        source_path = None
        source_file_identity = {}
        if isinstance(image, (str, os.PathLike)):
            path = os.fspath(image)
            try:
                stat = os.stat(path)
                source_path = os.path.abspath(path)
                identity = str(source_identity or source_path)
                version = (stat.st_mtime_ns, stat.st_size)
            except OSError:
                return []
            source_file_identity = {
                "path": source_path, "size_bytes": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
            }
            if cv2 is None:
                return []
            frame = cv2.imread(source_path)
            if frame is None:
                return []
            image_metadata = self._frame_image_metadata(
                frame, source_path=source_path, source_identity=identity,
                source_file_identity=source_file_identity,
            )
        else:
            frame = image
            base_identity = str(source_identity or "frame")
            if source_image_metadata is None:
                image_metadata = self._frame_image_metadata(
                    frame, source_path=None, source_identity=base_identity,
                )
            else:
                height, width = (int(frame.shape[0]), int(frame.shape[1]))
                channels = int(frame.shape[2]) if len(frame.shape) > 2 else 1
                if (
                    not isinstance(source_image_metadata, dict)
                    or source_image_metadata.get("source_identity") != base_identity
                    or source_image_metadata.get("width") != width
                    or source_image_metadata.get("height") != height
                    or source_image_metadata.get("channels") != channels
                    or not isinstance(source_image_metadata.get("pixel_sha256"), str)
                ):
                    raise ValueError("Source frame metadata does not match the decoded image.")
                image_metadata = dict(source_image_metadata)
            identity = f"{base_identity}:{image_metadata['pixel_sha256']}"
            image_metadata["source_identity"] = identity
            stat = os.stat(self._path(self.paths["yolo"]))
            version = (stat.st_mtime_ns, stat.st_size)
        key = ("yolo", identity, version, threshold,
               MODEL_REGISTRY["yolo"].preprocessing, "xyxy-original-bgr-v1")
        if key in self._prediction_cache and not raise_errors:
            self._prediction_cache.move_to_end(key)
            return [dict(item) for item in self._prediction_cache[key]]
        from .yolo.yolo_utils import detect_objects
        detections = detect_objects(frame, model, conf_threshold=threshold,
                                    raise_errors=raise_errors)
        for detection in detections:
            class_id = int(detection.get("class_id", -1))
            label = str(detection.get("label", ""))
            bbox = [float(value) for value in detection.get("bbox", [])]
            detection_material = json.dumps(
                [identity, class_id, bbox], separators=(",", ":"), ensure_ascii=False
            ).encode("utf-8")
            detection_id = hashlib.sha256(detection_material).hexdigest()
            detection["detection_id"] = detection_id
            detection["source_identity"] = identity
            detection["source_image_metadata"] = image_metadata
            detection["canonical_evidence"] = {
                "source": "yolo", "model_class_id": class_id,
                **map_model_label("yolo", label, self._taxonomy()),
            }
        if self._cache_size:
            self._prediction_cache[key] = detections
            self._prediction_cache.move_to_end(key)
            while len(self._prediction_cache) > self._cache_size:
                self._prediction_cache.popitem(last=False)
        return [dict(item) for item in detections]

    def _classify(self, key, image, source_identity=None):
        model = self._load_cnn(key)
        if model is None or cv2 is None:
            return {"model": key, "class_name": None, "class_index": None,
                    "confidence": None, "probabilities": None,
                    "status": "unavailable", "error": self._model_errors.get(key)}
        try:
            if isinstance(image, (str, os.PathLike)):
                frame = cv2.imread(os.fspath(image))
                if frame is None:
                    raise ValueError(f"Could not read image: {image}")
            else:
                frame = image
            if frame is None or not hasattr(frame, "shape") or len(frame.shape) < 2:
                raise ValueError("Expected a decoded image/frame")
            stat = os.stat(self._path(self.paths[key]))
            map_stat = os.stat(self._path(self.class_map_paths[key]))
            identity = self._image_cache_identity(frame, source_identity)
            cache_key = (key, identity, stat.st_mtime_ns, stat.st_size,
                         map_stat.st_mtime_ns, map_stat.st_size,
                         MODEL_REGISTRY[key].preprocessing,
                         action_inference_mode(self.config))
            if cache_key in self._prediction_cache:
                self._prediction_cache.move_to_end(cache_key)
                return dict(self._prediction_cache[cache_key])
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb)
            tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
            with torch.inference_mode():
                logits = model(tensor)
                expected_shape = (1, len(self._class_maps[key]))
                if not hasattr(logits, "shape") or tuple(logits.shape) != expected_shape:
                    raise ValueError(
                        f"Classifier returned logits with shape {getattr(logits, 'shape', None)}; "
                        f"expected {expected_shape}."
                    )
                if not bool(torch.isfinite(logits).all().item()):
                    raise ValueError("Classifier returned non-finite logits.")
                probabilities = torch.softmax(logits, dim=1)[0]
                if not bool(torch.isfinite(probabilities).all().item()):
                    raise ValueError("Classifier returned non-finite probabilities.")
                confidence, predicted = probabilities.max(dim=0)
            index = int(predicted.item())
            result = {
                "model": key,
                "class_name": self._class_maps[key].get(index),
                "class_index": index,
                "confidence": float(confidence.item()),
                "probabilities": {self._class_maps[key][i]: float(probabilities[i].item())
                                  for i in range(len(self._class_maps[key]))},
                "status": "ok",
            }
            if key == "action":
                result["inference_mode"] = action_inference_mode(self.config)
                result["input_strategy"] = "yolo_action_event_bbox_crop_bgr_to_rgb"
                result["input_strategy_reason"] = (
                    "Repository action ImageFolder examples are tightly framed, but their crop provenance "
                    "and equivalence to YOLO action_event boxes are unverified."
                )
            if self._cache_size:
                self._prediction_cache[cache_key] = result
                self._prediction_cache.move_to_end(cache_key)
                while len(self._prediction_cache) > self._cache_size:
                    self._prediction_cache.popitem(last=False)
            return dict(result)
        except Exception as exc:
            logger.error(f"{key} classification failed: {exc}", exception=True)
            return {"model": key, "class_name": None, "class_index": None,
                    "confidence": None, "probabilities": None,
                    "status": "error", "error": str(exc)}

    def classify_asset_result(self, image, source_identity=None):
        return self._classify("asset", image, source_identity)

    def action_frame_result(self, image, source_identity=None):
        """Reject full-frame action inference; the checkpoint route requires a verified ROI."""
        return {"model": "action", "class_name": None, "class_index": None,
                "confidence": None, "probabilities": None, "status": "not_applicable",
                "error": "Full-frame Action Classifier inference is disabled; provide a validated action-group detection crop.",
                "temporal_scope": "frame"}

    def action_crop_result(self, crop, source_identity=None):
        """Classify an action_event crop; experimental mode is explicitly marked."""
        if not action_inference_enabled(self.config):
            return {"model": "action", "class_name": None, "class_index": None,
                    "confidence": None, "probabilities": None, "status": "disabled",
                    "error": "Action inference is disabled; enable experimental inference in settings to probe action_event crops.",
                    "temporal_scope": "detection_crop"}
        result = self._classify("action", crop, source_identity)
        result["temporal_scope"] = "detection_crop"
        return result

    @staticmethod
    def aggregate_action_predictions(frames):
        """Aggregate repeat observations by action and unique sampled frame."""
        observations = {}
        for frame in frames or []:
            frame_id = frame.get("frame_index")
            timestamp = frame.get("timestamp_seconds")
            for prediction in frame.get("action_predictions", []):
                label = prediction.get("class_name")
                confidence = prediction.get("confidence")
                if prediction.get("status") != "ok" or not label or not isinstance(confidence, (int, float)):
                    continue
                observations.setdefault(label, {}).setdefault(frame_id, {
                    "confidence": float(confidence), "timestamp": timestamp,
                    "source_identity": prediction.get("source_identity"),
                    "source_frame_identity": prediction.get("source_frame_identity"),
                    "source_detection_id": prediction.get("source_detection_id"),
                    "source_class_id": prediction.get("source_class_id"),
                    "source_class_name": prediction.get("source_class_name"),
                    "region": prediction.get("region"),
                    "crop_metadata": prediction.get("crop_metadata"),
                    "canonical_evidence": prediction.get("canonical_evidence"),
                })
                current = observations[label][frame_id]
                if float(confidence) > current["confidence"]:
                    current["confidence"] = float(confidence)
                    current["timestamp"] = timestamp
                    for key in ("source_identity", "source_frame_identity", "source_detection_id",
                                "source_class_id", "source_class_name", "region", "crop_metadata",
                                "canonical_evidence"):
                        current[key] = prediction.get(key)
        aggregated = []
        for label, per_frame in observations.items():
            confidence_values = [item["confidence"] for item in per_frame.values()]
            timestamps = sorted(item["timestamp"] for item in per_frame.values()
                                if isinstance(item["timestamp"], (int, float)))
            aggregated.append({
                "class_name": label,
                "mean_confidence": sum(confidence_values) / len(confidence_values),
                "supporting_frames": len(per_frame),
                "timestamps_seconds": timestamps,
                "evidence": [dict(per_frame[key]) for key in sorted(per_frame, key=lambda value: -1 if value is None else value)],
                "suggested_tags": [],
                "tag_mapping_status": "review_required_no_verified_group_to_game_tag_mapping",
            })
        return sorted(aggregated, key=lambda item: (-item["supporting_frames"], -item["mean_confidence"], item["class_name"]))

    def action_video_frame_results(
        self,
        video_path,
        sample_positions=None,
        *,
        sample_interval_seconds=None,
        refinement_window_seconds=None,
        refinement_interval_seconds=None,
        include_action_classifier=True,
        cancel_check=None,
        progress_callback=None,
        collect_performance=False,
    ):
        """Sample video frames, run YOLO, and classify only eligible action-group ROIs."""
        if cv2 is None:
            return {"status": "unavailable", "temporal_scope": "frame_samples",
                    "frames": [], "error": RUNTIME_IMPORT_ERROR or "OpenCV unavailable"}
        total_started = time.perf_counter() if collect_performance else None
        performance = None
        if collect_performance:
            performance = {
                "stage_durations_ms": {},
                "counts": {
                    "requested_frames": 0,
                    "decoded_frames": 0,
                    "frames_passed_to_inference": 0,
                    "yolo_calls": 0,
                    "action_cnn_calls": 0,
                    "detections": 0,
                    "progress_callbacks": 0,
                    "failed_reads": 0,
                    "seek_failures": 0,
                    "invalid_seeks": 0,
                    "frame_identity_mismatches": 0,
                    "eof_events": 0,
                    "retries": 0,
                },
            }

        def record_duration(stage, started):
            if performance is not None and started is not None:
                durations = performance["stage_durations_ms"]
                durations[stage] = durations.get(stage, 0.0) + (
                    time.perf_counter() - started
                ) * 1000

        open_started = time.perf_counter() if performance is not None else None
        capture = cv2.VideoCapture(os.fspath(video_path))
        try:
            if not capture.isOpened():
                record_duration("video_open_and_metadata", open_started)
                result = {
                    "status": "error",
                    "temporal_scope": "frame_samples",
                    "frames": [],
                    "error": f"Could not open video: {video_path}",
                    "decode_status": "failed",
                    "decoder_diagnostics": {
                        "source_path": os.path.abspath(os.fspath(video_path)),
                        "decoder_backend": None,
                        "metadata": {},
                        "failures": [
                            {
                                "failure_stage": "open",
                                "requested_frame_index": None,
                                "actual_frame_index": None,
                                "operation": "open",
                                "frame_valid": False,
                                "thread_id": threading.get_ident(),
                                "consecutive_failures": 1,
                                "recoverable_by_later_sample": False,
                                "end_of_file": False,
                                "error": "VideoCapture.isOpened() returned false.",
                            }
                        ],
                        "eof_events": 0,
                        "retries": 0,
                    },
                }
                if performance is not None and total_started is not None:
                    performance["total_elapsed_ms"] = (
                        time.perf_counter() - total_started
                    ) * 1000
                    result["analysis_performance"] = performance
                return result
            backend_getter = getattr(capture, "getBackendName", None)
            decoder_backend = str(backend_getter()) if callable(backend_getter) else None
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if frame_count <= 0:
                record_duration("video_open_and_metadata", open_started)
                result = {
                    "status": "error",
                    "temporal_scope": "frame_samples",
                    "frames": [],
                    "error": "Video metadata reports no decodable frames.",
                    "decode_status": "failed",
                    "decoder_diagnostics": {
                        "source_path": os.path.abspath(os.fspath(video_path)),
                        "decoder_backend": decoder_backend,
                        "metadata": {"frame_count": frame_count},
                        "failures": [
                            {
                                "failure_stage": "metadata",
                                "requested_frame_index": None,
                                "actual_frame_index": None,
                                "operation": "metadata",
                                "frame_valid": False,
                                "thread_id": threading.get_ident(),
                                "consecutive_failures": 1,
                                "recoverable_by_later_sample": False,
                                "end_of_file": False,
                                "error": "CAP_PROP_FRAME_COUNT was not positive.",
                            }
                        ],
                        "eof_events": 0,
                        "retries": 0,
                    },
                }
                if performance is not None and total_started is not None:
                    performance["total_elapsed_ms"] = (
                        time.perf_counter() - total_started
                    ) * 1000
                    result["analysis_performance"] = performance
                return result
            fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
            duration = frame_count / fps if fps > 0 else 0
            interval = (
                self.action_sample_interval_seconds
                if sample_interval_seconds is None
                else float(sample_interval_seconds)
            )
            if not math.isfinite(interval) or interval < 0.5:
                raise ValueError("sample_interval_seconds must be finite and at least 0.5.")
            frame_width = int(capture.get(getattr(cv2, "CAP_PROP_FRAME_WIDTH", -1)) or 0)
            frame_height = int(capture.get(getattr(cv2, "CAP_PROP_FRAME_HEIGHT", -1)) or 0)
            decoder_metadata = {
                "frame_count": frame_count,
                "fps": fps,
                "duration_seconds": duration,
                "width": frame_width,
                "height": frame_height,
            }
            source_path = os.path.abspath(os.fspath(video_path))
            try:
                source_stat = os.stat(source_path)
                source_file_identity = {
                    "path": source_path, "size_bytes": int(source_stat.st_size),
                    "mtime_ns": int(source_stat.st_mtime_ns),
                }
            except OSError:
                source_file_identity = {"path": source_path, "size_bytes": None, "mtime_ns": None}
            source_identity = (f"{source_path}|size={source_file_identity['size_bytes']}"
                               f"|mtime_ns={source_file_identity['mtime_ns']}")
            record_duration("video_open_and_metadata", open_started)
            sampling_started = time.perf_counter() if performance is not None else None
            if sample_positions is not None:
                positions = tuple(max(0.0, min(1.0, float(value))) for value in sample_positions)
                indices = sorted({min(frame_count - 1, round(position * (frame_count - 1))) for position in positions})
            elif self.action_sample_positions:
                indices = sorted({min(frame_count - 1, round(position * (frame_count - 1)))
                                  for position in self.action_sample_positions})
            elif fps > 0 and duration > 0:
                times = []
                sample_time = interval / 2.0
                while sample_time < duration:
                    times.append(sample_time)
                    sample_time += interval
                if not times:
                    times = [duration / 2.0]
                indices = sorted({min(frame_count - 1, max(0, round(seconds * fps))) for seconds in times})
            else:
                indices = sorted({round(value * (frame_count - 1)) for value in (0.25, 0.5, 0.75)})
            record_duration("sample_selection", sampling_started)
            if performance is not None:
                performance["counts"]["requested_frames"] = len(indices)
            results = []
            decode_failures = []
            consecutive_decode_failures = 0
            eof_events = 0

            def failed_frame(
                index,
                stage,
                error,
                *,
                seek_succeeded=None,
                read_succeeded=None,
                frame_valid=False,
                actual_frame_index=None,
                actual_position=None,
                actual_timestamp=None,
                eof=False,
                eof_suspected=False,
            ):
                nonlocal consecutive_decode_failures, eof_events
                consecutive_decode_failures += 1
                if eof:
                    eof_events += 1
                if performance is not None:
                    if stage == "seek":
                        performance["counts"]["seek_failures"] += 1
                    elif stage == "invalid_seek":
                        performance["counts"]["invalid_seeks"] += 1
                    elif stage == "read":
                        performance["counts"]["failed_reads"] += 1
                    elif stage == "frame_identity":
                        performance["counts"]["frame_identity_mismatches"] += 1
                    if eof:
                        performance["counts"]["eof_events"] += 1
                diagnostic = {
                    "source_path": source_path,
                    "decoder_backend": decoder_backend,
                    "requested_frame_index": index,
                    "actual_frame_index": actual_frame_index,
                    "actual_frame_position": actual_position,
                    "actual_timestamp_seconds": actual_timestamp,
                    "operation": "seek_then_read",
                    "seek_succeeded": seek_succeeded,
                    "read_succeeded": read_succeeded,
                    "frame_valid": frame_valid,
                    "failure_stage": stage,
                    "metadata": decoder_metadata,
                    "thread_id": threading.get_ident(),
                    "consecutive_failures": consecutive_decode_failures,
                    "recoverable_by_later_sample": False,
                    "end_of_file": eof,
                    "eof_suspected": eof_suspected,
                    "error": error,
                }
                decode_failures.append(diagnostic)
                return {
                    "frame_index": index,
                    "actual_frame_index": actual_frame_index,
                    "timestamp_seconds": actual_timestamp,
                    "status": "error",
                    "error": error,
                    "decoder_diagnostic": diagnostic,
                    "sampling_stage": stage,
                    "detections": [],
                    "action_predictions": [],
                }

            # This checkpoint exposes one action-region class (action_event),
            # not the action_group_* labels used by an older prototype.
            supported_action_detections = {name for name in YOLO_CLASSES.values()
                                           if name == "action_event"}
            def inspect_frame(index, stage):
                if cancel_check and cancel_check():
                    return None
                decode_started = time.perf_counter() if performance is not None else None
                if index < 0 or index >= frame_count:
                    record_duration("frame_seek_and_decode", decode_started)
                    return failed_frame(
                        index,
                        "invalid_seek",
                        f"Requested frame {index} is outside 0..{frame_count - 1}.",
                    )
                seek_succeeded = capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                if not seek_succeeded:
                    record_duration("frame_seek_and_decode", decode_started)
                    return failed_frame(
                        index,
                        "seek",
                        f"Decoder rejected seek to frame {index}.",
                        seek_succeeded=False,
                    )
                ok, frame = capture.read()
                record_duration("frame_seek_and_decode", decode_started)
                frame_valid = (
                    ok
                    and frame is not None
                    and hasattr(frame, "size")
                    and frame.size > 0
                )
                actual_position = float(capture.get(cv2.CAP_PROP_POS_FRAMES))
                actual_timestamp_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
                actual_frame_index = (
                    int(round(actual_position)) - 1
                    if (
                        frame_valid
                        and math.isfinite(actual_position)
                        and actual_position >= 1
                    )
                    else None
                )
                actual_timestamp = (
                    actual_timestamp_ms / 1000.0
                    if math.isfinite(actual_timestamp_ms) and actual_timestamp_ms >= 0
                    else None
                )
                if not frame_valid:
                    reported_at_end = (
                        math.isfinite(actual_position) and actual_position >= frame_count
                    )
                    return failed_frame(
                        index,
                        "read",
                        f"Decoder failed while reading in-range frame {index}.",
                        seek_succeeded=True,
                        read_succeeded=False,
                        actual_frame_index=actual_frame_index,
                        actual_position=actual_position,
                        actual_timestamp=actual_timestamp,
                        eof=False,
                        eof_suspected=reported_at_end,
                    )
                if performance is not None:
                    performance["counts"]["decoded_frames"] += 1
                if actual_frame_index != index:
                    return failed_frame(
                        index,
                        "frame_identity",
                        (
                            f"Decoder returned frame {actual_frame_index!r} "
                            f"for requested frame {index}."
                        ),
                        seek_succeeded=True,
                        read_succeeded=True,
                        frame_valid=True,
                        actual_frame_index=actual_frame_index,
                        actual_position=actual_position,
                        actual_timestamp=actual_timestamp,
                    )
                if (
                    (frame_width > 0 and int(frame.shape[1]) != frame_width)
                    or (frame_height > 0 and int(frame.shape[0]) != frame_height)
                ):
                    return failed_frame(
                        index,
                        "frame_identity",
                        f"Decoded dimensions differ from video metadata at frame {index}.",
                        seek_succeeded=True,
                        read_succeeded=True,
                        frame_valid=True,
                        actual_frame_index=actual_frame_index,
                        actual_position=actual_position,
                        actual_timestamp=actual_timestamp,
                    )
                timestamp_method = "decoder_presentation_timestamp"
                if actual_timestamp is None:
                    if fps <= 0:
                        return failed_frame(
                            index,
                            "timestamp",
                            f"Timestamp unavailable for decoded frame {index}.",
                            seek_succeeded=True,
                            read_succeeded=True,
                            frame_valid=True,
                            actual_frame_index=actual_frame_index,
                            actual_position=actual_position,
                        )
                    actual_timestamp = index / fps
                    timestamp_method = "frame_rate_estimate"
                for previous_failure in decode_failures:
                    previous_failure["recoverable_by_later_sample"] = True
                consecutive_decode_failures = 0
                timestamp = actual_timestamp
                frame_identity = f"{source_identity}:frame={actual_frame_index}"
                identity_started = time.perf_counter() if performance is not None else None
                source_image_metadata = self._frame_image_metadata(
                    frame, source_path=source_path, source_identity=frame_identity,
                    frame_index=actual_frame_index, timestamp_seconds=timestamp,
                    source_file_identity=source_file_identity,
                )
                record_duration("frame_identity_and_preprocessing", identity_started)
                yolo_started = time.perf_counter() if performance is not None else None
                detections = self.detect_objects(
                    frame,
                    source_identity=frame_identity,
                    source_image_metadata=source_image_metadata,
                )
                record_duration("yolo_detection_total", yolo_started)
                if performance is not None:
                    performance["counts"]["yolo_calls"] += 1
                    performance["counts"]["frames_passed_to_inference"] += 1
                    performance["counts"]["detections"] += len(detections)
                provenance = {"model": "yolo", "checkpoint": self._path(self.paths["yolo"]),
                              "confidence_threshold": self.confidence_threshold,
                              "preprocessing": MODEL_REGISTRY["yolo"].preprocessing}
                for detection in detections:
                    class_name = str(detection.get("label", ""))
                    class_id = detection.get("class_id")
                    if class_id is None:
                        class_id = next((key for key, value in YOLO_CLASSES.items()
                                         if value == class_name), None)
                        if class_id is not None:
                            detection["class_id"] = int(class_id)
                    detection["source_path"] = source_path
                    detection["source_identity"] = frame_identity
                    detection["source_image_metadata"] = source_image_metadata
                    detection["model_provenance"] = provenance
                    detection["detection_id"] = detection.get("detection_id") or hashlib.sha256(
                        json.dumps([frame_identity, class_id, detection.get("bbox")],
                                   separators=(",", ":"), default=str).encode("utf-8")
                    ).hexdigest()
                    detection["canonical_evidence"] = {
                        "source": "yolo", "model_class_id": detection.get("class_id"),
                        **map_model_label("yolo", class_name, self._taxonomy()),
                    }
                eligible = [item for item in detections if item.get("label") in supported_action_detections]
                # Action CNN training files are ImageFolder images and include
                # tight action imagery, but sample provenance is unavailable.
                # The default path therefore remains explicitly experimental.
                action_predictions = []
                inference_enabled = (
                    include_action_classifier and action_inference_enabled(self.config)
                )
                action_started = time.perf_counter() if (
                    performance is not None and inference_enabled
                ) else None
                for detection in detections:
                    is_action_crop_eligible = detection.get("label") in supported_action_detections
                    detection["downstream_decisions"] = {
                        "action_cnn": {
                            "eligible": is_action_crop_eligible,
                            "status": ("eligible_pending" if inference_enabled else
                                       "skipped_inference_disabled") if is_action_crop_eligible else
                                      "not_eligible_class",
                            "reason": (None if is_action_crop_eligible and inference_enabled else
                                       "Action CNN is restricted to action_event boxes." if
                                       not is_action_crop_eligible else
                            "Experimental Action CNN inference is explicitly disabled in configuration."),
                        }
                    }
                if inference_enabled:
                    from .yolo.yolo_utils import extract_detection_crop
                    for detection_number, detection in enumerate(eligible):
                        decision = detection["downstream_decisions"]["action_cnn"]
                        crop = extract_detection_crop(frame, detection)
                        bbox = detection.get("bbox") or []
                        detection_id = detection.get("detection_id") or hashlib.sha256(
                            json.dumps([frame_identity, detection.get("class_id"), bbox],
                                       separators=(",", ":"), default=str).encode("utf-8")
                        ).hexdigest()
                        crop_identity = f"{frame_identity}:detection:{detection_id}"
                        if crop is None:
                            decision.update({"status": "skipped_empty_crop",
                                             "reason": "The action_event box produced an empty crop."})
                            action_predictions.append({
                                "model": "action", "status": "error", "class_name": None,
                                "class_index": None, "confidence": None,
                                "source_identity": crop_identity,
                                "source_frame_identity": frame_identity,
                                "source_path": source_path, "frame_index": index,
                                "timestamp_seconds": timestamp,
                                "source_detection_id": detection_id,
                                "source_class_id": detection.get("class_id"),
                                "source_class_name": detection.get("label"),
                                "region": list(bbox),
                                "error": "YOLO action_event box produced an empty crop.",
                            })
                            continue
                        crop_metadata = self._crop_image_metadata(
                            crop, source_frame=source_image_metadata,
                            detection_id=detection_id, bbox=bbox,
                        )
                        try:
                            prediction = self.action_crop_result(crop, source_identity=crop_identity)
                        except Exception as exc:
                            prediction = {
                                "model": "action", "status": "error", "class_name": None,
                                "class_index": None, "confidence": None,
                                "source_identity": crop_identity,
                                "error": f"Action CNN invocation failed: {type(exc).__name__}: {exc}",
                            }
                        decision.update({
                            "status": "classified" if prediction.get("status") == "ok" else "inference_failed",
                            "action_prediction_index": len(action_predictions),
                            "prediction_status": prediction.get("status"),
                            "reason": prediction.get("error"),
                        })
                        if performance is not None:
                            performance["counts"]["action_cnn_calls"] += 1
                        prediction.update({
                            "source_identity": crop_identity,
                            "source_frame_identity": frame_identity,
                            "source_path": source_path, "frame_index": index,
                            "timestamp_seconds": timestamp,
                            "source_detection_id": detection_id,
                            "source_class_id": detection.get("class_id"),
                            "source_class_name": detection.get("label"),
                            "region": list(bbox), "crop_metadata": crop_metadata,
                            "model_provenance": {
                                "model": "action", "checkpoint": self._path(self.paths["action"]),
                                "class_map": self._path(self.class_map_paths["action"]),
                                "preprocessing": MODEL_REGISTRY["action"].preprocessing,
                                "input_strategy": "yolo_action_event_bbox_crop_bgr_to_rgb",
                            },
                        })
                        if prediction.get("class_name"):
                            prediction["canonical_evidence"] = {
                                "source": "action", "model_class_id": prediction.get("class_index"),
                                **map_model_label("action", prediction["class_name"], self._taxonomy()),
                            }
                        action_predictions.append(prediction)
                record_duration("action_crop_and_cnn_total", action_started)
                location_detections = [item for item in detections
                                       if str(item.get("label", "")).startswith("location_")]
                canonical_evidence = []
                for detection in detections:
                    mapping = detection.get("canonical_evidence", {})
                    canonical_evidence.append({
                        "source": "yolo", "dimension": mapping.get("dimension", "unmapped"),
                        "label": detection.get("label"), "concept_id": mapping.get("concept_id"),
                        "canonical_label": mapping.get("canonical_label"),
                        "mapping_status": mapping.get("status", "unknown_label"),
                        "model_class_id": detection.get("class_id"),
                        "confidence": detection.get("confidence"), "frame_index": index,
                        "timestamp_seconds": timestamp, "region": detection.get("bbox"),
                        "source_path": source_path, "source_identity": frame_identity,
                        "detection_id": detection.get("detection_id"),
                        "source_image_metadata": source_image_metadata,
                        "model_provenance": provenance,
                    })
                for prediction in action_predictions:
                    mapping = prediction.get("canonical_evidence", {})
                    if mapping.get("concept_id"):
                        canonical_evidence.append({
                            "source": "action", "dimension": mapping.get("dimension", "action"),
                            "label": prediction.get("class_name"), "concept_id": mapping.get("concept_id"),
                            "canonical_label": mapping.get("canonical_label"),
                            "mapping_status": mapping.get("status", "mapped"),
                            "model_class_id": prediction.get("class_index"),
                            "confidence": prediction.get("confidence"), "frame_index": index,
                            "timestamp_seconds": timestamp, "region": prediction.get("region"),
                            "source_path": source_path,
                            "source_identity": prediction.get("source_identity"),
                            "source_frame_identity": frame_identity,
                            "source_detection_id": prediction.get("source_detection_id"),
                            "source_image_metadata": source_image_metadata,
                            "crop_metadata": prediction.get("crop_metadata"),
                            "model_provenance": prediction.get("model_provenance"),
                        })
                return {
                    "frame_index": actual_frame_index,
                    "actual_frame_index": actual_frame_index,
                    "timestamp_seconds": timestamp,
                    "timestamp_method": timestamp_method,
                    "source_identity": frame_identity,
                    "source_image_metadata": source_image_metadata,
                    "status": "unclassified_action_region" if eligible else "no_action_region",
                    "sampling_stage": stage,
                    "detections": detections,
                    "relevant_detections": eligible,
                    "location_detections": location_detections,
                    "action_predictions": action_predictions,
                    "canonical_evidence": canonical_evidence,
                }

            for sample_number, index in enumerate(indices):
                observed = inspect_frame(index, "coarse")
                if observed is not None:
                    results.append(observed)
                if progress_callback:
                    progress_started = time.perf_counter() if performance is not None else None
                    progress_callback(int((sample_number + 1) / max(1, len(indices)) *
                                          (80 if len(indices) else 100)))
                    record_duration("progress_callback_emit", progress_started)
                    if performance is not None:
                        performance["counts"]["progress_callbacks"] += 1
            aggregation_started = time.perf_counter() if performance is not None else None
            from .temporal_segments import group_action_regions
            candidates = group_action_regions(results, duration,
                sample_interval=interval,
                max_gap_seconds=interval * 2.1)
            record_duration("coarse_grouping", aggregation_started)
            refinement_started = time.perf_counter() if performance is not None else None
            action_config = self.config.get("ai", {}).get("action", {})
            window = max(
                0.5,
                float(
                    action_config.get("refinement_window_seconds", 2.0)
                    if refinement_window_seconds is None
                    else refinement_window_seconds
                ),
            )
            dense_interval = max(
                0.1,
                float(
                    action_config.get("refinement_interval_seconds", 0.5)
                    if refinement_interval_seconds is None
                    else refinement_interval_seconds
                ),
            )
            coarse_set = set(indices)
            refined_indices = set()
            if fps > 0:
                for candidate in candidates:
                    for boundary in (candidate["start"], candidate["end"]):
                        current = max(0.0, boundary - window)
                        stop = min(duration, boundary + window)
                        while current <= stop:
                            frame_index = min(frame_count - 1, max(0, round(current * fps)))
                            if frame_index not in coarse_set:
                                refined_indices.add(frame_index)
                            current += dense_interval
            record_duration("refinement_index_selection", refinement_started)
            if performance is not None:
                performance["counts"]["requested_frames"] += len(refined_indices)
            for refined_number, index in enumerate(sorted(refined_indices)):
                observed = inspect_frame(index, "targeted_refinement")
                if cancel_check and cancel_check():
                    break
                if observed is not None:
                    results.append(observed)
                if progress_callback and refined_indices:
                    progress_started = time.perf_counter() if performance is not None else None
                    progress_callback(80 + int((refined_number + 1) /
                                               len(refined_indices) * 20))
                    record_duration("progress_callback_emit", progress_started)
                    if performance is not None:
                        performance["counts"]["progress_callbacks"] += 1
            aggregation_started = time.perf_counter() if performance is not None else None
            results.sort(key=lambda item: (item.get("frame_index", -1), item.get("sampling_stage", "")))
            candidates = group_action_regions(results, duration,
                # Targeted refinement adds evidence around coarse boundaries,
                # but must not shrink the provisional padding interval.
                sample_interval=dense_interval,
                max_gap_seconds=interval * 2.1)
            aggregation = self.aggregate_action_predictions(results)
            record_duration("final_grouping_and_aggregation", aggregation_started)
            inference_attempted = any(frame.get("action_predictions") for frame in results)
            inference_errors = [prediction.get("error") for frame in results
                                for prediction in frame.get("action_predictions", [])
                                if prediction.get("status") in ("error", "unavailable")]
            inference_mode = action_inference_mode(self.config)
            if not include_action_classifier:
                classifier_status = "not_requested_for_clip_proposal_generation"
            elif aggregation:
                classifier_status = (
                    "partial_inference_errors" if inference_errors else
                    "verified_contract_inference" if inference_mode == "verified" else
                    "experimental_unvalidated")
            elif inference_errors:
                classifier_status = ("unavailable" if any(
                    prediction.get("status") == "unavailable" for frame in results
                    for prediction in frame.get("action_predictions", [])) else "inference_error")
            elif inference_mode == "verified":
                classifier_status = "no_prediction"
            elif inference_mode == "experimental_unvalidated":
                classifier_status = "no_prediction" if inference_attempted else "no_action_event_regions"
            else:
                classifier_status = "disabled_by_configuration"
            status = "cancelled" if cancel_check and cancel_check() else (
                "error" if decode_failures else
                "inference_error" if inference_attempted and not aggregation and inference_errors else
                "partial_inference_errors" if aggregation and inference_errors else
                "ok" if aggregation else "suggestions_unclassified" if candidates
                else "no_action_event_detections")
            result = {"status": status,
                    "temporal_scope": "sampled_action_group_regions",
                    "video_metadata": {"source_path": os.path.abspath(video_path),
                                       "duration_seconds": duration, "fps": fps,
                                       "width": frame_width, "height": frame_height,
                                       "frame_count": frame_count,
                                       "source_file_identity": source_file_identity,
                                       "source_identity": source_identity},
                    "model_provenance": {"yolo_checkpoint": self._path(self.paths["yolo"]),
                        "yolo_class_mapping": "ai.model_registry.YOLO_CLASSES",
                        "action_classifier_status": classifier_status},
                    "sample_interval_seconds": interval,
                    "targeted_refinement": {"window_seconds": window,
                        "interval_seconds": dense_interval,
                        "sampled_frame_count": len(refined_indices)},
                    "sampled_frame_count": len(results), "aggregation": aggregation,
                    "candidate_segments": candidates,
                    "suggested_tags": [],
                    "tag_mapping_status": "fine_grained_tags_require_manual_review",
                    "review_suggestion_generation": "deferred_to_vid_tagger",
                    "review_suggestion_generation_reason": (
                        "Vid Tagger creates provenance-checked review alternatives; no final tag is selected here."),
                    "action_classifier_status": classifier_status,
                    "action_inference_mode": inference_mode,
                    "action_inference_disabled_reason": (
                        "ai.action.experimental_inference_enabled is false."
                        if inference_mode == "disabled" else None),
                    "action_inference_errors": inference_errors,
                    "action_training_evidence": {
                        "loader": "torchvision.datasets.ImageFolder",
                        "stored_training_images_are_image_files": True,
                        "training_preprocessing": "RandomResizedCrop(224), RandomHorizontalFlip, ToTensor, ImageNet normalization",
                        "validation_preprocessing": "Resize(256), CenterCrop(224), ToTensor, ImageNet normalization",
                        "image_origin_or_detection_crop_equivalence": "unverified",
                        "experimental_strategy": "YOLO action_event bbox crop, then RGB Resize(256)/CenterCrop(224) normalization",
                        "experimental_strategy_reason": (
                            "Repository examples appear tightly framed; source/crop provenance is absent, "
                            "so default crop inference remains experimental rather than a verified match."
                        ),
                    },
                    "supported_action_detection_classes": sorted(supported_action_detections),
                    "decode_status": (
                        "failed" if decode_failures and not any(
                            frame.get("status") != "error" for frame in results
                        ) else "partial" if decode_failures else "complete"
                    ),
                    "decoder_diagnostics": {
                        "source_path": source_path,
                        "decoder_backend": decoder_backend,
                        "metadata": decoder_metadata,
                        "failures": decode_failures,
                        "eof_events": eof_events,
                        "retries": 0,
                    },
                    "frames": results}
            if decode_failures:
                first_failure = decode_failures[0]
                result["error"] = (
                    f"Video analysis is incomplete: {len(decode_failures)} "
                    f"sampled frame decode/identity failure(s); first failure at "
                    f"frame {first_failure['requested_frame_index']} "
                    f"({first_failure['failure_stage']})."
                )
                logger.warning(
                    "Sampled video decode incomplete: "
                    + json.dumps(
                        {
                            "source_path": source_path,
                            "decoder_backend": decoder_backend,
                            "metadata": decoder_metadata,
                            "requested_frame_count": (
                                performance["counts"]["requested_frames"]
                                if performance is not None
                                else None
                            ),
                            "decoded_frame_count": (
                                performance["counts"]["decoded_frames"]
                                if performance is not None
                                else sum(
                                    frame.get("status") != "error"
                                    for frame in results
                                )
                            ),
                            "failure_count": len(decode_failures),
                            "first_failures": [
                                {
                                    "requested_frame_index": item[
                                        "requested_frame_index"
                                    ],
                                    "failure_stage": item["failure_stage"],
                                    "actual_frame_index": item["actual_frame_index"],
                                    "consecutive_failures": item[
                                        "consecutive_failures"
                                    ],
                                }
                                for item in decode_failures[:5]
                            ],
                            "thread_id": threading.get_ident(),
                        },
                        sort_keys=True,
                    )
                )
            if performance is not None and total_started is not None:
                performance["total_elapsed_ms"] = (
                    time.perf_counter() - total_started
                ) * 1000
                result["analysis_performance"] = performance
            return result
        finally:
            capture.release()

    # Compatibility adapters for existing GUI screens, which expect strings.
    def classify_asset(self, image):
        return self.classify_asset_result(image).get("class_name") or "unknown_asset"

    def suggest_action(self, image):
        return self.action_frame_result(image).get("class_name") or "unknown_action"

    def diagnostics(self):
        report = {"device": str(self.device), "runtime_import_error": RUNTIME_IMPORT_ERROR,
                  "models": {}}
        for key, spec in MODEL_REGISTRY.items():
            item = spec.as_dict()
            checkpoint = Path(item["checkpoint"])
            item["checkpoint_exists"] = checkpoint.is_file()
            item["checkpoint_bytes"] = checkpoint.stat().st_size if checkpoint.is_file() else 0
            item["status"] = "not_loaded"
            if key == "yolo":
                model = self.yolo_model
                if model:
                    item["class_names"] = list(model.class_names)
                    item["class_mapping_valid"] = model.class_names == [YOLO_CLASSES[i] for i in range(32)]
                    item["status"] = "loaded" if item["class_mapping_valid"] else "invalid_mapping"
                elif key in self._model_errors:
                    item["status"] = "unavailable"
                    item["error"] = self._model_errors[key]
            else:
                model = self._load_cnn(key)
                item["class_map_path"] = str(spec.resolved_class_map())
                try:
                    mapping = self._read_class_map(key)
                    expected = self._EXPECTED_MAPS[key]
                    item["class_count"] = len(mapping)
                    item["mapping_valid"] = validate_class_map(mapping, expected)["valid"]
                    item["class_to_index"] = mapping
                except Exception as exc:
                    item["mapping_valid"] = False
                    item["error"] = str(exc)
                if model is not None:
                    item["output_count"] = int(model.fc.out_features)
                    item["status"] = "loaded" if item.get("mapping_valid") and item["output_count"] == item.get("class_count") else "invalid_mapping_or_output"
                elif key in self._model_errors:
                    item["status"] = "unavailable"
                    item["error"] = self._model_errors[key]
            report["models"][key] = item
        return report
