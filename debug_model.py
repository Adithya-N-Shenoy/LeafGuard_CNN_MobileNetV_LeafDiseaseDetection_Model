import tensorflow as tf
import numpy as np
from pathlib import Path
import json

def debug_model():
    """Debug the current model state"""
    print("🔍 Debugging Model State")
    print("=" * 50)
    
    # Check if model files exist
    model_path = Path('models/leaf_disease_model.h5')
    metadata_path = Path('models/model_metadata.json')
    metrics_path = Path('models/model_metrics.json')
    
    print(f"📁 Model file exists: {model_path.exists()}")
    print(f"📁 Metadata exists: {metadata_path.exists()}")
    print(f"📁 Metrics exists: {metrics_path.exists()}")
    
    if model_path.exists():
        try:
            # Load model
            model = tf.keras.models.load_model(str(model_path))
            print("✅ Model loaded successfully")
            
            # Check model architecture
            print(f"🧮 Model layers: {len(model.layers)}")
            print(f"📊 Model output shape: {model.output_shape}")
            
            # Check if it's a test/demo model
            if len(model.layers) < 5:
                print("⚠️  This appears to be a simple/demo model")
            else:
                print("✅ This appears to be a proper trained model")
                
        except Exception as e:
            print(f"❌ Error loading model: {e}")
    
    if metadata_path.exists():
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        print(f"🎯 Classes: {metadata.get('class_names', [])}")
        print(f"📐 Image size: {metadata.get('img_size', 'Unknown')}")
        print(f"🔧 Model type: {metadata.get('model_type', 'Unknown')}")
    
    if metrics_path.exists():
        with open(metrics_path, 'r') as f:
            metrics = json.load(f)
        print(f"📈 Current metrics: {metrics}")

def test_prediction():
    """Test model prediction with sample data"""
    print("\n🧪 Testing Model Predictions")
    print("=" * 50)
    
    if not Path('models/leaf_disease_model.h5').exists():
        print("❌ No model found to test")
        return
    
    try:
        model = tf.keras.models.load_model('models/leaf_disease_model.h5')
        
        # Create random test image
        test_image = np.random.random((1, 224, 224, 3)).astype(np.float32)
        
        # Make prediction
        prediction = model.predict(test_image, verbose=0)
        
        print(f"📊 Prediction shape: {prediction.shape}")
        print(f"🎯 Prediction values: {prediction[0]}")
        print(f"🔍 Max confidence: {np.max(prediction[0]):.4f}")
        print(f"🎯 Predicted class index: {np.argmax(prediction[0])}")
        
        # Check if predictions are diverse
        if np.max(prediction[0]) > 0.9 and np.min(prediction[0]) < 0.1:
            print("✅ Predictions look diverse (good)")
        else:
            print("⚠️  Predictions may not be diverse (model might not be trained properly)")
            
    except Exception as e:
        print(f"❌ Prediction test failed: {e}")

if __name__ == "__main__":
    debug_model()
    test_prediction()