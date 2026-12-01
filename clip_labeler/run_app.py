from __future__ import annotations

import argparse
import sys
import traceback

from PySide6.QtWidgets import QApplication

from .app import ClipLabelerWindow
from .logging_config import configure_logging
from .taxonomy import TaxonomyEngine


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv if argv is None else argv)
    program = arguments[0] if arguments else "clip_labeler.run_app"
    application_arguments = arguments[1:] if arguments else []
    parser = argparse.ArgumentParser(
        prog="Clip Labeler",
        description="Launch the independent Clip Labeler & Dataset Builder.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"Clip Labeler taxonomy v{TaxonomyEngine().taxonomy_version}",
    )
    parsed, qt_arguments = parser.parse_known_args(application_arguments)
    del parsed
    app: QApplication | None = None
    window: ClipLabelerWindow | None = None
    logger = None
    try:
        logger = configure_logging()
        logger.info("Starting application.")
        app = QApplication([program, *qt_arguments])
        app.setApplicationName("Clip Labeler")
        window = ClipLabelerWindow()
        window.showMaximized()
        if not window.isVisible():
            raise RuntimeError("Qt created the main window but did not make it visible.")
        exit_code = app.exec()
        logger.info("Application event loop exited with code %s.", exit_code)
        return exit_code
    except Exception:
        if logger is not None:
            logger.exception("Application startup or event loop failed.")
        traceback.print_exc()
        return 1
    finally:
        if window is not None:
            window.close()
        if window is not None and window.database is not None:
            window.database.close()


if __name__ == "__main__":
    raise SystemExit(main())
