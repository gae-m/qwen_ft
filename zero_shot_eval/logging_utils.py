import logging
from pathlib import Path
import sys

from tqdm import tqdm


class TqdmStreamHandler(logging.StreamHandler):
    """Writes log lines via `tqdm.write` so active progress bars are never corrupted."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            tqdm.write(msg, file=self.stream)
            self.flush()
        except Exception:
            self.handleError(record)


class LoggingConfigurator:
    """Configures root logging to emit structured messages to both stdout and a log file."""

    _FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    _DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

    @classmethod
    def configure(cls, log_file: Path, level_name: str = "INFO") -> logging.Logger:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        level = getattr(logging, level_name.upper(), logging.INFO)

        formatter = logging.Formatter(fmt=cls._FORMAT, datefmt=cls._DATE_FORMAT)

        stdout_handler = TqdmStreamHandler(sys.stdout)
        stdout_handler.setLevel(level)
        stdout_handler.setFormatter(formatter)

        file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)

        root_logger = logging.getLogger()
        root_logger.setLevel(level)
        root_logger.handlers.clear()
        root_logger.addHandler(stdout_handler)
        root_logger.addHandler(file_handler)

        logging.getLogger("urllib3").setLevel(logging.WARNING)
        logging.getLogger("filelock").setLevel(logging.WARNING)

        logger = logging.getLogger("zeroshot_eval")
        logger.info("Logging initialized (level=%s, log_file=%s)", level_name.upper(), log_file)
        return logger