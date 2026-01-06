import hashlib
import logging

def setup_logger(name, level="INFO"):
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler = logging.StreamHandler()
    handler.setFormatter(formatter)
    
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        logger.addHandler(handler)
        
    return logger

def get_content_hash(content: bytes) -> str:
    """Computes SHA256 hash of binary content."""
    return hashlib.sha256(content).hexdigest()
