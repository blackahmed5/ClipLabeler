import cv2
import json
from pathlib import Path
from ..logging_adapter import get_logger

logger = get_logger("YOLO Utils")

def detect_objects(image_path, model, conf_threshold=None, *, raise_errors=False):
    if model is None:
        logger.error("YOLO model not provided to detect_objects function.")
        return []
    
    detections = []
    try:
        image = image_path if hasattr(image_path, "shape") else cv2.imread(image_path)
        if image is None:
            logger.error(f"Could not read image file: {image_path}")
            return []

        height, width = image.shape[:2]
        if conf_threshold is None:
            conf_threshold = getattr(getattr(model, "pipeline", None), "confidence_threshold", 0.25)
        # Ultralytics' numpy prediction interface expects OpenCV BGR arrays.
        results = model.predict(image)
        
        if results is None:
            return []

        for result in results:
            boxes = result.boxes
            for box in boxes:
                confidence = float(box.conf.item() if hasattr(box.conf, "item") else box.conf)
                if confidence < conf_threshold:
                    continue
                class_id = int(box.cls.item() if hasattr(box.cls, "item") else box.cls)
                if class_id < 0 or class_id >= len(model.class_names):
                    logger.warning(f"Ignoring YOLO class id outside checkpoint names: {class_id}")
                    continue
                coords = box.xyxy[0].tolist()
                x1, y1, x2, y2 = [float(value) for value in coords]
                x1, x2 = max(0.0, min(x1, width)), max(0.0, min(x2, width))
                y1, y2 = max(0.0, min(y1, height)), max(0.0, min(y2, height))
                if x2 <= x1 or y2 <= y1:
                    continue
                detections.append({
                    'bbox': (x1, y1, x2, y2),
                    'class_id': class_id,
                    'label': model.class_names[class_id],
                    'confidence': confidence,
                    'image_width': int(width),
                    'image_height': int(height),
                    'coordinate_system': 'xyxy pixels in original image',
                })

    except Exception as e:
        logger.error(f"Error during YOLO detection: {e}", exception=True)
        if raise_errors:
            raise

    return detections


def extract_detection_crop(image, detection):
    """Crop a detection from the original BGR image, clipping defensively."""
    if image is None or not hasattr(image, "shape") or image.ndim < 2:
        return None
    height, width = image.shape[:2]
    try:
        x1, y1, x2, y2 = detection["bbox"]
        left = max(0, min(width, int(x1)))
        top = max(0, min(height, int(y1)))
        right = max(0, min(width, int(x2 + 0.999999)))
        bottom = max(0, min(height, int(y2 + 0.999999)))
    except (KeyError, TypeError, ValueError):
        return None
    if right <= left or bottom <= top:
        return None
    crop = image[top:bottom, left:right]
    return crop if crop.size else None


def classify_detection_crop(image, detection, pipeline, source_identity=None):
    """Classify a supported detection crop with the asset CNN, never its full frame."""
    crop = extract_detection_crop(image, detection)
    if crop is None:
        return {
            'model': 'asset', 'class_name': None, 'class_index': None,
            'confidence': None, 'probabilities': None, 'status': 'error',
            'error': 'Detection bounding box produced an empty crop.',
        }
    bbox = ','.join(f'{float(value):.3f}' for value in detection['bbox'])
    identity = f'{source_identity or "frame"}:detection:{detection.get("class_id")}:{bbox}'
    return pipeline.classify_asset_result(crop, source_identity=identity)

def get_class_names(model):
    """Returns class names from the YOLO model."""
    if model and hasattr(model, 'names'):
        return list(model.names.values())
    return []
