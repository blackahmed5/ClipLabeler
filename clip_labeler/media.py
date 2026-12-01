from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

from PIL import Image

from .runtime_paths import publish_temporary_file, temporary_directory


class MediaError(RuntimeError):
    pass


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class MediaService:
    def __init__(self, *, ffmpeg_path: str | Path | None = None,
                 ffprobe_path: str | Path | None = None):
        self.ffmpeg_path = self._resolve_tool(ffmpeg_path, "ffmpeg")
        self.ffprobe_path = self._resolve_tool(ffprobe_path, "ffprobe")

    @staticmethod
    def _resolve_tool(configured: str | Path | None, name: str) -> str:
        candidate = str(configured) if configured else shutil.which(name)
        if not candidate or not Path(candidate).is_file():
            raise MediaError(
                f"{name} executable was not found. Configure its path or add it to PATH."
            )
        return str(Path(candidate).resolve())

    @staticmethod
    def _run(command: list[str], *, timeout: int = 600) -> subprocess.CompletedProcess[str]:
        startupinfo = None
        if os.name == "nt":
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        try:
            return subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                timeout=timeout,
                startupinfo=startupinfo,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            detail = getattr(exc, "stderr", None) or str(exc)
            raise MediaError(f"Media command failed: {detail[-1600:]}") from exc

    def probe_video(self, path: str | Path) -> dict[str, Any]:
        source = Path(path).resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Video source does not exist: {source}")
        result = self._run(
            [
                self.ffprobe_path,
                "-v", "error",
                "-show_entries",
                "format=format_name,duration,size:"
                "stream=codec_type,codec_name,width,height,avg_frame_rate,r_frame_rate,duration",
                "-of", "json",
                str(source),
            ],
            timeout=60,
        )
        try:
            data = json.loads(result.stdout)
            video_streams = [
                stream for stream in data["streams"]
                if stream.get("codec_type") == "video"
            ]
            video = video_streams[0]
            duration = float(data["format"]["duration"])
            width, height = int(video["width"]), int(video["height"])
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise MediaError(f"Could not read valid video metadata from {source}.") from exc
        if duration <= 0 or width <= 0 or height <= 0:
            raise MediaError(f"Video has invalid duration or dimensions: {source}")
        return {
            "path": str(source),
            "sha256": sha256_file(source),
            "size_bytes": source.stat().st_size,
            "container": data.get("format", {}).get("format_name"),
            "duration_ms": round(duration * 1000),
            "width": width,
            "height": height,
            "video_codec": video.get("codec_name"),
            "frame_rate": video.get("avg_frame_rate") or video.get("r_frame_rate"),
            "audio_codecs": [
                stream.get("codec_name") for stream in data["streams"]
                if stream.get("codec_type") == "audio"
            ],
        }

    @staticmethod
    def probe_image(path: str | Path) -> dict[str, Any]:
        source = Path(path).resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Image source does not exist: {source}")
        try:
            with Image.open(source) as image:
                image.load()
                width, height = image.size
                image_format = image.format
        except (OSError, ValueError) as exc:
            raise MediaError(f"Image cannot be decoded: {source}") from exc
        if width <= 0 or height <= 0:
            raise MediaError(f"Image has invalid dimensions: {source}")
        return {
            "path": str(source),
            "sha256": sha256_file(source),
            "size_bytes": source.stat().st_size,
            "format": image_format,
            "width": width,
            "height": height,
        }

    def extract_frame(
        self,
        source_path: str | Path,
        timestamp_ms: int,
        output_path: str | Path,
        *,
        source_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if isinstance(timestamp_ms, bool) or timestamp_ms < 0:
            raise ValueError("Frame timestamp must be a non-negative integer.")
        import cv2

        source = Path(source_path).resolve()
        target = Path(output_path).resolve()
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite an existing frame: {target}")
        if source_metadata is None:
            metadata = self.probe_video(source)
        else:
            metadata_path = Path(str(source_metadata.get("path", ""))).resolve()
            if (
                metadata_path != source
                or not isinstance(source_metadata.get("duration_ms"), int)
                or source_metadata["duration_ms"] <= 0
                or not isinstance(source_metadata.get("sha256"), str)
            ):
                raise ValueError("Source metadata does not match the video to decode.")
            metadata = source_metadata
        if timestamp_ms >= metadata["duration_ms"]:
            raise ValueError("Frame timestamp must be before the end of the source video.")
        target.parent.mkdir(parents=True, exist_ok=True)
        capture = cv2.VideoCapture(str(source))
        try:
            if not capture.isOpened():
                raise MediaError(
                    "OpenCV could not open video: "
                    + json.dumps(
                        {
                            "source_path": str(source),
                            "decoder_backend": None,
                            "requested_timestamp_ms": timestamp_ms,
                            "failure_stage": "open",
                            "frame_valid": False,
                            "metadata": {
                                key: metadata.get(key)
                                for key in ("width", "height", "frame_rate", "duration_ms")
                            },
                            "thread_id": threading.get_ident(),
                            "consecutive_failures": 1,
                            "retries": 0,
                            "end_of_file": False,
                        },
                        sort_keys=True,
                    )
                )
            backend = capture.getBackendName()
            decoder_metadata = {
                "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "fps": float(capture.get(cv2.CAP_PROP_FPS)),
                "frame_count": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
                "duration_ms": metadata["duration_ms"],
            }
            seek_succeeded = capture.set(
                cv2.CAP_PROP_POS_MSEC, float(timestamp_ms)
            )
            if not seek_succeeded:
                raise MediaError(
                    "OpenCV rejected the video seek: "
                    + json.dumps(
                        {
                            "source_path": str(source),
                            "decoder_backend": backend,
                            "requested_timestamp_ms": timestamp_ms,
                            "reported_timestamp_ms": capture.get(cv2.CAP_PROP_POS_MSEC),
                            "reported_frame_position": capture.get(
                                cv2.CAP_PROP_POS_FRAMES
                            ),
                            "failure_stage": "seek",
                            "frame_valid": False,
                            "metadata": decoder_metadata,
                            "thread_id": threading.get_ident(),
                            "consecutive_failures": 1,
                            "recoverable_by_later_sample": None,
                            "retries": 0,
                            "end_of_file": False,
                        },
                        sort_keys=True,
                    )
                )
            ok, frame = capture.read()
            frame_valid = (
                ok
                and frame is not None
                and hasattr(frame, "size")
                and frame.size > 0
            )
            if not frame_valid:
                reported_frame_position = float(
                    capture.get(cv2.CAP_PROP_POS_FRAMES)
                )
                reported_timestamp_ms = float(
                    capture.get(cv2.CAP_PROP_POS_MSEC)
                )
                raise MediaError(
                    "OpenCV failed to decode the requested video frame: "
                    + json.dumps(
                        {
                            "source_path": str(source),
                            "decoder_backend": backend,
                            "requested_timestamp_ms": timestamp_ms,
                            "operation": "seek_then_read",
                            "seek_succeeded": True,
                            "reported_timestamp_ms": reported_timestamp_ms,
                            "reported_frame_position": reported_frame_position,
                            "failure_stage": "read",
                            "frame_valid": False,
                            "metadata": decoder_metadata,
                            "thread_id": threading.get_ident(),
                            "consecutive_failures": 1,
                            "recoverable_by_later_sample": None,
                            "retries": 0,
                            "end_of_file": False,
                            "eof_suspected": (
                                reported_timestamp_ms >= metadata["duration_ms"]
                                or (
                                    decoder_metadata["frame_count"] > 0
                                    and reported_frame_position >= decoder_metadata["frame_count"]
                                )
                            ),
                        },
                        sort_keys=True,
                    )
                )
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            frame_index = max(0, int(capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
            position_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
            if position_ms >= 0 and (position_ms > 0 or frame_index == 0):
                decoded_timestamp_ms = round(position_ms)
                timestamp_method = "opencv_frame_position"
            elif fps > 0:
                decoded_timestamp_ms = round(frame_index * 1000 / fps)
                timestamp_method = "frame_index_over_frame_rate"
            else:
                raise MediaError("Decoded frame timestamp is unavailable from OpenCV.")
            height, width = frame.shape[:2]
            encoded, buffer = cv2.imencode(target.suffix or ".jpg", frame)
            if not encoded:
                raise MediaError(f"OpenCV could not encode extracted frame: {target}")
            with target.open("xb") as stream:
                stream.write(buffer.tobytes())
        except Exception:
            target.unlink(missing_ok=True)
            raise
        finally:
            capture.release()
        return {
            "source_path": str(source),
            "source_sha256": metadata["sha256"],
            "requested_timestamp_ms": timestamp_ms,
            "timestamp_ms": decoded_timestamp_ms,
            "timestamp_method": timestamp_method,
            "frame_index": frame_index,
            "frame_rate": fps,
            "decoder_backend": backend,
            "width": width,
            "height": height,
            "color_format": "BGR",
            "frame_sha256": sha256_file(target),
            "output_path": str(target),
        }

    def probe_webm(self, path: str | Path) -> dict[str, Any]:
        target = Path(path).resolve()
        result = self._run(
            [
                self.ffprobe_path,
                "-v", "error",
                "-show_entries",
                "format=format_name,duration:"
                "stream=codec_type,codec_name,width,height",
                "-of", "json",
                str(target),
            ],
            timeout=60,
        )
        try:
            data = json.loads(result.stdout)
            format_names = data["format"]["format_name"].split(",")
            video = next(
                stream for stream in data["streams"]
                if stream.get("codec_type") == "video"
            )
            duration = float(data["format"]["duration"])
        except (KeyError, StopIteration, TypeError, ValueError) as exc:
            raise MediaError(f"Could not read valid WebM metadata from {target}.") from exc
        if "webm" not in format_names:
            raise MediaError(f"Output is not a WebM container: {target}")
        if video.get("codec_name") not in {"vp8", "vp9", "av1"}:
            raise MediaError(f"Unsupported WebM video codec: {video.get('codec_name')}")
        audio_codecs = [
            stream.get("codec_name") for stream in data["streams"]
            if stream.get("codec_type") == "audio"
        ]
        if any(codec not in {"opus", "vorbis"} for codec in audio_codecs):
            raise MediaError(f"Unsupported WebM audio codec: {audio_codecs}")
        return {
            "container": "webm",
            "duration_seconds": duration,
            "width": int(video["width"]),
            "height": int(video["height"]),
            "video_codec": video["codec_name"],
            "audio_codecs": audio_codecs,
        }

    def export_webm_clip(self, source_path: str | Path, start_ms: int, end_ms: int,
                         output_path: str | Path, *, bitrate: str = "1600k",
                         crf: int = 34) -> dict[str, Any]:
        source = Path(source_path).resolve()
        target = Path(output_path).resolve()
        if target.suffix.lower() != ".webm":
            raise ValueError("Normal video export destination must end with .webm.")
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite an existing export: {target}")
        if start_ms < 0 or end_ms <= start_ms:
            raise ValueError("Clip interval must satisfy 0 <= start_ms < end_ms.")
        source_info = self.probe_video(source)
        if end_ms > source_info["duration_ms"]:
            raise ValueError("Clip end time exceeds the source video duration.")
        target.parent.mkdir(parents=True, exist_ok=True)
        duration_seconds = (end_ms - start_ms) / 1000
        with temporary_directory("video-export") as temporary_directory_path:
            temporary = temporary_directory_path / "encoded-clip.webm"
            command = [
                self.ffmpeg_path,
                "-hide_banner", "-v", "error",
                "-i", str(source),
                "-ss", f"{start_ms / 1000:.3f}",
                "-t", f"{duration_seconds:.3f}",
                "-map", "0:v:0", "-map", "0:a?",
                "-c:v", "libvpx-vp9", "-b:v", bitrate, "-crf", str(int(crf)),
                "-deadline", "good", "-cpu-used", "5",
                "-c:a", "libopus", "-b:a", "96k",
                "-f", "webm", "-y", str(temporary),
            ]
            self._run(command)
            result = self.probe_webm(temporary)
            frame_duration_seconds = 1.0 / 30.0
            frame_rate = source_info.get("frame_rate")
            if isinstance(frame_rate, str) and "/" in frame_rate:
                try:
                    numerator, denominator = frame_rate.split("/", 1)
                    fps = float(numerator) / float(denominator)
                    if fps > 0:
                        frame_duration_seconds = 1.0 / fps
                except (TypeError, ValueError, ZeroDivisionError):
                    pass
            tolerance = max(0.050, 2.0 * frame_duration_seconds)
            if abs(result["duration_seconds"] - duration_seconds) > tolerance:
                raise MediaError(
                    f"Export duration {result['duration_seconds']:.3f}s does not match "
                    f"the requested {duration_seconds:.3f}s interval."
                )
            self._run(
                [
                    self.ffmpeg_path, "-hide_banner", "-v", "error",
                    "-i", str(temporary), "-map", "0:v:0", "-f", "null", "-",
                ],
                timeout=600,
            )
            publish_temporary_file(temporary, target)
        result.update(
            {
                "path": str(target),
                "sha256": sha256_file(target),
                "source_path": str(source),
                "source_sha256": source_info["sha256"],
                "start_ms": start_ms,
                "end_ms": end_ms,
                "decoded": True,
            }
        )
        return result
