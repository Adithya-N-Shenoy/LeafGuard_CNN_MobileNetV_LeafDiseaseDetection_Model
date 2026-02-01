import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from pathlib import Path
import json
import sys

class LeafDiseaseModel:
    def __init__(self, img_size=(224, 224)):
        self.img_size = img_size
        self.model = None
        self.history = None
        self.class_names = []
        
    def setup_data_paths(self):
        """Setup dataset path - try combined first, then individual"""
        datasets_to_try = [
            'datasets/combined_dataset',
            'datasets/plant_village', 
            'datasets/new_diseases'
        ]
        
        for data_path in datasets_to_try:
            path = Path(data_path)
            if path.exists():
                class_dirs = [d for d in path.iterdir() if d.is_dir()]
                if len(class_dirs) >= 2:  # Need at least 2 classes
                    print(f"📁 Using dataset: {data_path}")
                    print(f"🎯 Found {len(class_dirs)} classes")
                    return path
        
        raise FileNotFoundError("No valid dataset found! Run datasets/fix_dataset_structure.py first")

    def build_model(self, num_classes):
        """Build CNN model"""
        # Use transfer learning with MobileNet for faster training
        base_model = tf.keras.applications.MobileNetV2(
            weights='imagenet',
            include_top=False,
            input_shape=(*self.img_size, 3)
        )
        
        base_model.trainable = False  # Freeze base model initially
        
        model = keras.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.3),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        self.model = model
        return model

    def load_data(self, data_dir):
        """Load and preprocess image data"""
        print("📊 Loading and preprocessing data...")
        
        datagen = tf.keras.preprocessing.image.ImageDataGenerator(
            rescale=1./255,
            validation_split=0.2,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            zoom_range=0.2,
            fill_mode='nearest'
        )
        
        train_generator = datagen.flow_from_directory(
            data_dir,
            target_size=self.img_size,
            batch_size=32,
            subset='training',
            class_mode='categorical',
            shuffle=True
        )
        
        val_generator = datagen.flow_from_directory(
            data_dir,
            target_size=self.img_size,
            batch_size=32,
            subset='validation',
            class_mode='categorical',
            shuffle=False
        )
        
        self.class_names = list(train_generator.class_indices.keys())
        print(f"🎯 Classes: {self.class_names}")
        print(f"📈 Training samples: {train_generator.samples}")
        print(f"📊 Validation samples: {val_generator.samples}")
        
        return train_generator, val_generator
    
    def train(self, train_generator, val_generator, epochs=20):
        """Train the model"""
        callbacks = [
            keras.callbacks.EarlyStopping(
                patience=8, 
                restore_best_weights=True,
                monitor='val_accuracy'
            ),
            keras.callbacks.ReduceLROnPlateau(
                factor=0.2, 
                patience=5,
                min_lr=1e-7
            ),
            keras.callbacks.ModelCheckpoint(
                'models/best_leaf_model.h5', 
                save_best_only=True,
                monitor='val_accuracy'
            )
        ]
        
        print("🚀 Starting model training...")
        
        self.history = self.model.fit(
            train_generator,
            epochs=epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history
    
    def evaluate_model(self, test_generator):
        """Evaluate model performance"""
        print("📋 Evaluating model performance...")
        
        predictions = self.model.predict(test_generator)
        y_pred = np.argmax(predictions, axis=1)
        y_true = test_generator.classes
        
        accuracy = accuracy_score(y_true, y_pred)
        cm = confusion_matrix(y_true, y_pred)
        report = classification_report(y_true, y_pred, target_names=self.class_names, output_dict=True)
        
        from sklearn.metrics import precision_recall_fscore_support
        precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted')
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm.tolist(),
            'classification_report': report,
            'class_names': self.class_names
        }
        
        return metrics, y_true, y_pred, predictions
    
    def save_model(self, path='models/leaf_disease_model.h5'):
        """Save trained model and metadata"""
        Path('models').mkdir(exist_ok=True)
        
        self.model.save(path)
        
        metadata = {
            'class_names': self.class_names,
            'img_size': self.img_size,
            'model_type': 'MobileNetV2'
        }
        
        with open('models/model_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"💾 Model saved to {path}")

def main():
    """Main training function"""
    # Create models directory
    Path('models').mkdir(exist_ok=True)
    
    # Initialize model
    model = LeafDiseaseModel(img_size=(224, 224))
    
    try:
        # Setup data paths
        data_dir = model.setup_data_paths()
        
        # Load data
        train_gen, val_gen = model.load_data(data_dir)
        
        # Build model
        num_classes = len(train_gen.class_indices)
        print(f"🧮 Building model for {num_classes} classes...")
        model.build_model(num_classes)
        
        print("🧮 Model architecture:")
        model.model.summary()
        
        # Train model
        history = model.train(train_gen, val_gen, epochs=20)
        
        # Evaluate model
        metrics, y_true, y_pred, predictions = model.evaluate_model(val_gen)
        
        # Print results
        print("\n🎯 Final Model Performance:")
        print(f"✅ Accuracy: {metrics['accuracy']:.4f}")
        print(f"✅ Precision: {metrics['precision']:.4f}")
        print(f"✅ Recall: {metrics['recall']:.4f}")
        print(f"✅ F1-Score: {metrics['f1_score']:.4f}")
        

        
        # Save model and metrics
        model.save_model()
        
        with open('models/model_metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        
        print("🎉 Training completed successfully!")
        
    except Exception as e:
        print(f"❌ Error during training: {e}")
        print("\n💡 Solution: Run python datasets/fix_dataset_structure.py first")

if __name__ == "__main__":
    main()