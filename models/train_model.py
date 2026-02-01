import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import cv2
import os
from pathlib import Path

class LeafDiseaseModel:
    def __init__(self, img_size=(224, 224)):
        self.img_size = img_size
        self.model = None
        self.history = None
        
    def build_model(self, num_classes):
        """Build CNN model for leaf disease classification"""
        base_model = tf.keras.applications.EfficientNetB3(
            weights='imagenet',
            include_top=False,
            input_shape=(*self.img_size, 3)
        )
        
        base_model.trainable = True
        
        model = keras.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.3),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.0001),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        self.model = model
        return model
    
    def load_data(self, data_dir):
        """Load and preprocess image data"""
        datagen = tf.keras.preprocessing.image.ImageDataGenerator(
            rescale=1./255,
            validation_split=0.2,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            fill_mode='nearest'
        )
        
        train_generator = datagen.flow_from_directory(
            data_dir,
            target_size=self.img_size,
            batch_size=32,
            subset='training',
            class_mode='categorical'
        )
        
        val_generator = datagen.flow_from_directory(
            data_dir,
            target_size=self.img_size,
            batch_size=32,
            subset='validation',
            class_mode='categorical'
        )
        
        return train_generator, val_generator
    
    def train(self, train_generator, val_generator, epochs=50):
        """Train the model"""
        callbacks = [
            keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(factor=0.2, patience=5),
            keras.callbacks.ModelCheckpoint('models/best_model.h5', save_best_only=True)
        ]
        
        self.history = self.model.fit(
            train_generator,
            epochs=epochs,
            validation_data=val_generator,
            callbacks=callbacks
        )
        
        return self.history
    
    def evaluate_model(self, test_generator):
        """Evaluate model performance"""
        predictions = self.model.predict(test_generator)
        y_pred = np.argmax(predictions, axis=1)
        y_true = test_generator.classes
        
        # Calculate metrics
        accuracy = accuracy_score(y_true, y_pred)
        cm = confusion_matrix(y_true, y_pred)
        report = classification_report(y_true, y_pred, target_names=test_generator.class_indices.keys())
        
        return accuracy, cm, report, y_true, y_pred
    
    def save_model(self, path):
        """Save trained model"""
        self.model.save(path)

def main():
    # Initialize model
    model = LeafDiseaseModel()
    
    # Load data (adjust path as needed)
    train_gen, val_gen = model.load_data('datasets/plant_village')
    
    # Build model
    num_classes = len(train_gen.class_indices)
    model.build_model(num_classes)
    
    # Train model
    history = model.train(train_gen, val_gen, epochs=50)
    
    # Evaluate model
    accuracy, cm, report, y_true, y_pred = model.evaluate_model(val_gen)
    
    print(f"Model Accuracy: {accuracy:.4f}")
    print("Classification Report:")
    print(report)
    
    # Save model
    model.save_model('models/leaf_disease_model.h5')

if __name__ == "__main__":
    main()