import pandas as pd
import numpy as np
import cv2
from sklearn.metrics import mean_squared_error, mean_absolute_error
import json

def load_metrics(y_true, y_pred, y_pred_proba=None):
    """Calculate comprehensive metrics"""
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        confusion_matrix, classification_report, mean_squared_error,
        mean_absolute_error
    )
    
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='weighted'),
        'recall': recall_score(y_true, y_pred, average='weighted'),
        'f1_score': f1_score(y_true, y_pred, average='weighted'),
        'mse': mean_squared_error(y_true, y_pred),
        'mae': mean_absolute_error(y_true, y_pred)
    }
    
    return metrics

def preprocess_image(image_path, img_size=(224, 224)):
    """Preprocess image for model prediction"""
    try:
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError("Could not read image")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, img_size)
        image = image / 255.0
        image = np.expand_dims(image, axis=0)
        return image
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        raise