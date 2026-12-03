import logging
from pathlib import Path
import sys

from tqdm import tqdm


class TqdmStreamHandler(logging.StreamHandler):
    """Console handler routing log lines through `tqdm.write` without breaking progress bars."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            tqdm.write(msg, file=sys.stdout)
            self.flush()
        except Exception:
            self.handleError(record)


class LoggingConfigurator:
    """Configures dual stdout + file logging with explicit log file and verbosity level."""

    @classmethod
    def configure(cls, log_file: Path, level_name: str) -> None:
        level = getattr(logging, level_name.upper(), None)
        if not isinstance(level, int):
            raise ValueError(f"Unsupported log level: {level_name}")

        log_file.parent.mkdir(parents=True, exist_ok=True)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        console_handler = TqdmStreamHandler()
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)

        file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)

        root_logger = logging.getLogger()
        root_logger.setLevel(level)
        root_logger.handlers.clear()
        root_logger.addHandler(console_handler)
        root_logger.addHandler(file_handler)