"""
Centralized logging configuration.
"""

import logging
import logging.handlers
from pathlib import Path
from config.settings import LoggingConfig


def setup_logger(name: str, log_file: Path = None) -> logging.Logger:
    """
    Configure a logger with both console and file handlers.
    
    Args:
        name: Logger name
        log_file: Path to log file (optional)
    
    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(LoggingConfig.LOG_LEVEL)
    
    # Formatter
    formatter = logging.Formatter(LoggingConfig.LOG_FORMAT)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(LoggingConfig.LOG_LEVEL)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.handlers.RotatingFileHandler(
            log_file,
            maxBytes=10*1024*1024,  # 10MB
            backupCount=5
        )
        file_handler.setLevel(LoggingConfig.LOG_LEVEL)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


# Global logger
logger = setup_logger(__name__)
