"""Simple logging module for ascend-inference."""
import logging
import sys

# Global logger instance
global_logger = None

def setup_global_logger(name="ascend_inference", level=logging.INFO):
    """Setup and return a global logger."""
    global global_logger
    if global_logger is not None:
        return global_logger
    
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level)
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    
    global_logger = logger
    return logger

# Auto-setup on import
if global_logger is None:
    setup_global_logger()
