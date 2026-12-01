import os
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from clip_labeler.ui.video_workspace import VideoPreview


class SyntheticVideoPreviewPlaybackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qt_app = QApplication.instance() or QApplication([])
        repository_root = Path(__file__).resolve().parents[2]
        bundled_ffmpeg = (
            repository_root / "ffmpeg-8.0-essentials_build" / "bin" / "ffmpeg.exe"
        )
        cls.ffmpeg = str(bundled_ffmpeg if bundled_ffmpeg.is_file() else shutil.which("ffmpeg") or "")
        if not cls.ffmpeg or not Path(cls.ffmpeg).is_file():
            raise unittest.SkipTest("FFmpeg is unavailable for synthetic preview media.")

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)
        self.first_video = self._create_video("red", 3, "first.mp4")
        self.second_video = self._create_video("blue", 1, "second.mp4")
        self.preview = VideoPreview()

    def tearDown(self):
        self.preview.clear()
        self.preview.deleteLater()
        self.qt_app.processEvents()
        self.temp_dir.cleanup()

    def _create_video(self, color, duration, name):
        output = self.temp_path / name
        subprocess.run(
            [
                self.ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color=c={color}:size=160x90:rate=15:duration={duration}",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-threads",
                "1",
                str(output),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        return output

    def _wait_for(self, predicate, timeout_seconds=5):
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            self.qt_app.processEvents()
            if predicate():
                return True
            QTest.qWait(20)
        return predicate()

    def test_play_pause_seek_switch_end_and_clear_states(self):
        self.preview.load(self.first_video, duration_ms=3000, frame_rate=15)
        self.assertTrue(
            self._wait_for(
                lambda: self.preview.player.mediaStatus()
                in (
                    QMediaPlayer.MediaStatus.LoadedMedia,
                    QMediaPlayer.MediaStatus.BufferedMedia,
                )
            ),
            (
                f"status={self.preview.player.mediaStatus()}, "
                f"source={self.preview.player.source().toLocalFile()}, "
                f"error={self.preview.player.errorString()}"
            ),
        )
        self.preview.player.play()
        self.assertTrue(
            self._wait_for(
                lambda: self.preview.player.playbackState()
                == QMediaPlayer.PlaybackState.PlayingState
            )
        )
        self.preview.player.pause()
        self.assertTrue(
            self._wait_for(
                lambda: self.preview.player.playbackState()
                == QMediaPlayer.PlaybackState.PausedState
            )
        )
        self.preview.seek_to(2500)
        self.assertTrue(self._wait_for(lambda: self.preview.player.position() >= 2400))

        self.preview.load(self.second_video, duration_ms=1000, frame_rate=15)
        self.assertTrue(
            self._wait_for(
                lambda: self.preview.player.mediaStatus()
                in (
                    QMediaPlayer.MediaStatus.LoadedMedia,
                    QMediaPlayer.MediaStatus.BufferedMedia,
                )
                and Path(self.preview.player.source().toLocalFile()).resolve()
                == self.second_video.resolve()
            ),
            (
                f"status={self.preview.player.mediaStatus()}, "
                f"source={self.preview.player.source().toLocalFile()}, "
                f"error={self.preview.player.errorString()}"
            ),
        )
        self.assertNotEqual(
            self.preview.player.playbackState(),
            QMediaPlayer.PlaybackState.PlayingState,
        )
        self.assertLessEqual(self.preview.player.position(), 1000)

        self.preview.set_playback_bounds(300, 600)
        self.preview.seek_to(900)
        self.assertEqual(self.preview.seek_slider.value(), 600)
        self.preview.seek_to(300)
        self.preview.player.play()
        self.assertTrue(
            self._wait_for(
                lambda: self.preview.player.playbackState()
                != QMediaPlayer.PlaybackState.PlayingState
                and self.preview.player.position() >= 590
            )
        )

        self.preview.clear()
        self.assertTrue(self.preview.player.source().isEmpty())
        self.assertNotEqual(
            self.preview.player.playbackState(),
            QMediaPlayer.PlaybackState.PlayingState,
        )

    def test_qt_multimedia_plays_synthetic_vp9_webm(self):
        webm = self.temp_path / "synthetic-vp9.webm"
        subprocess.run(
            [
                self.ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=160x90:rate=15:duration=1",
                "-an",
                "-c:v",
                "libvpx-vp9",
                "-deadline",
                "realtime",
                "-cpu-used",
                "8",
                "-threads",
                "1",
                "-b:v",
                "0",
                "-crf",
                "35",
                str(webm),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.preview.load(webm, duration_ms=1000, frame_rate=15)
        loaded_statuses = (
            QMediaPlayer.MediaStatus.LoadedMedia,
            QMediaPlayer.MediaStatus.BufferedMedia,
        )
        self.assertTrue(
            self._wait_for(
                lambda: self.preview.player.mediaStatus() in loaded_statuses
            ),
            (
                f"status={self.preview.player.mediaStatus()}, "
                f"error={self.preview.player.errorString()}"
            ),
        )
        self.preview.player.play()
        self.assertTrue(
            self._wait_for(
                lambda: self.preview.player.playbackState()
                == QMediaPlayer.PlaybackState.PlayingState
            )
        )


if __name__ == "__main__":
    unittest.main()
