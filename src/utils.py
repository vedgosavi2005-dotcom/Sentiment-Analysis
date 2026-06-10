import os
import joblib
import logging

def setup_logger(name="sentiment_analysis"):
    """Set up and return a configured logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger

logger = setup_logger()

def ensure_dir(directory):
    """Ensure that a directory exists, creating it if necessary."""
    if not os.path.exists(directory):
        os.makedirs(directory)
        logger.info(f"Created directory: {directory}")

def save_model(model, filename):
    """Save a model using joblib."""
    ensure_dir('models')
    filepath = os.path.join('models', filename)
    joblib.dump(model, filepath)
    logger.info(f"Model saved to {filepath}")

def load_model(filename):
    """Load a model using joblib."""
    filepath = os.path.join('models', filename)
    if os.path.exists(filepath):
        model = joblib.load(filepath)
        logger.info(f"Model loaded from {filepath}")
        return model
    else:
        logger.error(f"Model file not found: {filepath}")
        return None
