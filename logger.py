from pathlib import Path
from typing import Optional

from loguru import logger


def setup_logging(level: str = "INFO", file_path: Optional[str] = None) -> None:
    logger.remove()
    logger.add(lambda msg: print(msg, end=""), level=level)
    if file_path:
        log_path = Path(file_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logger.add(log_path, level=level, rotation="10 MB", enqueue=True)
