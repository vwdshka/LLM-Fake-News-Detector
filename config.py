import os
import logging

class Config:
    # Paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODELS_DIR = os.path.join(BASE_DIR, "models_fixed")
    
    # Model Limitations
    LSTM_MAX_LEN = 120
    BERT_MAX_LEN = 128
    
    # Inference Settings
    BATCH_SIZE = 1  # Increase value for batch API endpoints.
    CONFIDENCE_THRESHOLD = 0.5
    
    # Labels
    LABEL_REAL = "REAL NEWS"
    LABEL_FAKE = "FAKE NEWS"

    # Logging Configuration
    LOG_LEVEL = logging.INFO
    LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

def setup_logging():
    logging.basicConfig(level=Config.LOG_LEVEL, format=Config.LOG_FORMAT)