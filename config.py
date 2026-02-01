import os
from pathlib import Path

class Config:
    # Flask settings
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'your-secret-key-here'
    
    # File upload settings
    UPLOAD_FOLDER = 'static/uploads'
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
    
    # Gemini AI settings
    GEMINI_API_KEY = os.environ.get('GEMINI_API_KEY') or 'AIzaSyAnlz2_ib_ZisOfluE6U3BN4KS_7kbDaKc'
    
    # Model settings
    MODEL_PATH = 'models/leaf_disease_model.h5'
    METADATA_PATH = 'models/model_metadata.json'
    
    # Analytics settings
    ANALYTICS_PATH = 'data/analytics.json'