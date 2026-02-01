import tensorflow as tf
import numpy as np
import json
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from datetime import datetime

class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder for NumPy data types"""
    def default(self, obj):
        if isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32, np.float16)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)

def evaluate_model_on_test_dataset():
    """Evaluate the trained model on test dataset and generate comprehensive metrics"""
    
    print("🧪 Evaluating Model on Test Dataset")
    print("=" * 50)
    
    # Load model and metadata
    try:
        model = tf.keras.models.load_model('models/leaf_disease_model.h5')
        with open('models/model_metadata.json', 'r') as f:
            metadata = json.load(f)
        
        # Filter classes to only include our 11 target classes
        all_class_names = metadata['class_names']
        target_classes = [
            'Pepper__bell___Bacterial_spot',
            'Pepper__bell___healthy', 
            'Potato___Early_blight',
            'Potato___Late_blight',
            'Potato___healthy',
            'Tomato_Bacterial_spot',
            'Tomato_Early_blight',
            'Tomato_Late_blight',
            'Tomato_Leaf_Mold',
            'Tomato__Tomato_YellowLeaf__Curl_Virus',
            'Tomato_healthy'
        ]
        
        # Create mapping from original classes to our filtered classes
        class_indices = [i for i, name in enumerate(all_class_names) if name in target_classes]
        class_names = [name for name in all_class_names if name in target_classes]
        
        print(f"✅ Loaded model with {len(all_class_names)} total classes")
        print(f"🎯 Filtered to {len(class_names)} target classes")
        print(f"📋 Classes: {class_names}")
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    # Test dataset path
    test_dir = Path('test_dataset')
    if not test_dir.exists():
        print("❌ Test dataset not found! Run create_test_dataset.py first")
        return
    
    # Collect all test images and their true labels
    test_images = []
    true_labels = []
    image_paths = []
    
    print("📊 Collecting test images...")
    for class_idx, class_name in enumerate(class_names):
        class_dir = test_dir / class_name
        if class_dir.exists():
            image_files = list(class_dir.glob('*.jpg')) + list(class_dir.glob('*.jpeg')) + list(class_dir.glob('*.png'))
            for img_path in image_files:
                test_images.append(str(img_path))
                true_labels.append(class_idx)
                image_paths.append(str(img_path))
            print(f"   {class_name}: {len(image_files)} images")
        else:
            print(f"   ❌ Directory not found: {class_dir}")
    
    if len(test_images) == 0:
        print("❌ No test images found!")
        return
    
    print(f"📈 Found {len(test_images)} test images across {len(class_names)} classes")
    
    # Preprocess and predict
    predictions = []
    confidences = []
    all_predictions_proba = []
    
    img_size = tuple(metadata.get('img_size', [224, 224]))
    
    for i, img_path in enumerate(test_images):
        try:
            # Preprocess image
            image = tf.keras.preprocessing.image.load_img(img_path, target_size=img_size)
            image_array = tf.keras.preprocessing.image.img_to_array(image)
            image_array = tf.expand_dims(image_array, 0)
            image_array = image_array / 255.0
            
            # Predict
            prediction = model.predict(image_array, verbose=0)
            
            # Filter predictions to only our target classes
            filtered_prediction = prediction[0][class_indices]
            predicted_class = np.argmax(filtered_prediction)
            confidence = np.max(filtered_prediction)
            
            predictions.append(int(predicted_class))
            confidences.append(float(confidence))
            all_predictions_proba.append([float(x) for x in filtered_prediction.tolist()])
            
            if (i + 1) % 10 == 0:
                print(f"🔍 Processed {i + 1}/{len(test_images)} images")
                
        except Exception as e:
            print(f"❌ Error processing {img_path}: {e}")
            predictions.append(-1)
            confidences.append(0.0)
            all_predictions_proba.append([0.0] * len(class_names))
    
    # Filter out invalid predictions
    valid_indices = [i for i, pred in enumerate(predictions) if pred != -1]
    valid_true = [int(true_labels[i]) for i in valid_indices]
    valid_pred = [int(predictions[i]) for i in valid_indices]
    valid_confidences = [float(confidences[i]) for i in valid_indices]
    
    if len(valid_true) == 0:
        print("❌ No valid predictions!")
        return
    
    print(f"✅ Valid predictions: {len(valid_true)}")
    
    # Calculate metrics
    print("\n📈 Calculating metrics...")
    
    # Overall accuracy
    overall_accuracy = float(accuracy_score(valid_true, valid_pred))
    print(f"📊 Overall Accuracy: {overall_accuracy:.4f}")
    
    # Generate confusion matrix
    print("🎯 Generating confusion matrix...")
    cm = confusion_matrix(valid_true, valid_pred, labels=list(range(len(class_names))))
    print(f"📏 Confusion Matrix Shape: {cm.shape}")
    print("🔢 Confusion Matrix:")
    print(cm)
    
    # Class-wise accuracy
    class_accuracy = {}
    for i, class_name in enumerate(class_names):
        if i < len(cm):
            correct_predictions = int(cm[i, i])
            total_predictions = int(sum(cm[i, :]))
            accuracy = float(correct_predictions / total_predictions) if total_predictions > 0 else 0.0
            class_accuracy[class_name] = accuracy
            print(f"   {class_name}: {accuracy:.4f} ({correct_predictions}/{total_predictions})")
    
    # Generate classification report
    print("📋 Generating classification report...")
    report = classification_report(valid_true, valid_pred, target_names=class_names, output_dict=True)
    
    # Convert NumPy types in report to native Python types
    for key, value in report.items():
        if isinstance(value, dict):
            for subkey, subvalue in value.items():
                if hasattr(subvalue, 'item'):
                    report[key][subkey] = subvalue.item()
        elif hasattr(value, 'item'):
            report[key] = value.item()
    
    # Save results
    results = {
        'timestamp': datetime.now().isoformat(),
        'overall_accuracy': overall_accuracy,
        'class_accuracy': class_accuracy,
        'confusion_matrix': cm.tolist(),
        'classification_report': report,
        'total_test_images': len(valid_true),
        'class_names': class_names,
        'all_predictions': all_predictions_proba,
        'true_labels': valid_true,
        'predicted_labels': valid_pred
    }
    
    # Create results directory
    results_dir = Path('evaluation_results')
    results_dir.mkdir(exist_ok=True)
    
    # Save JSON results with custom encoder
    with open(results_dir / 'model_evaluation.json', 'w') as f:
        json.dump(results, f, indent=2, cls=NumpyEncoder)
    
    # Generate visualization
    print("🖼️ Generating visualizations...")
    generate_evaluation_visualizations(results, class_names)
    
    print(f"\n🎯 Evaluation Complete!")
    print(f"✅ Overall Accuracy: {overall_accuracy:.4f} ({overall_accuracy*100:.2f}%)")
    print(f"✅ Tested on {len(valid_true)} images across {len(class_names)} classes")
    print(f"💾 Results saved to evaluation_results/")

def generate_evaluation_visualizations(results, class_names):
    """Generate visualization plots for evaluation results"""
    
    try:
        # 1. Class-wise accuracy bar chart
        print("📊 Creating class accuracy chart...")
        plt.figure(figsize=(14, 8))
        classes = list(results['class_accuracy'].keys())
        accuracies = [results['class_accuracy'][cls] for cls in classes]
        
        colors = []
        for acc in accuracies:
            if acc >= 0.8:
                colors.append('#51cf66')  # Green
            elif acc >= 0.6:
                colors.append('#ffd43b')  # Yellow
            else:
                colors.append('#ff6b6b')  # Red
        
        bars = plt.bar(classes, accuracies, color=colors, alpha=0.8)
        plt.axhline(y=results['overall_accuracy'], color='blue', linestyle='--', 
                    linewidth=2, label=f'Overall Accuracy: {results["overall_accuracy"]:.4f}')
        
        # Add value labels on bars
        for bar, accuracy in zip(bars, accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{accuracy:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.title('Class-wise Accuracy (11 Classes)', fontsize=16, fontweight='bold')
        plt.xlabel('Classes', fontsize=12)
        plt.ylabel('Accuracy', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('evaluation_results/class_accuracy.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Class accuracy chart saved")
        
        # 2. Confusion matrix heatmap (11x11)
        print("🎯 Creating confusion matrix...")
        plt.figure(figsize=(14, 12))
        cm = np.array(results['confusion_matrix'])
        
        print(f"📏 Confusion matrix shape: {cm.shape}")
        print(f"🔢 Confusion matrix data:")
        print(cm)
        
        # Create shortened class names for better display
        short_names = []
        for name in class_names:
            short_name = name.replace('Pepper__bell___', 'Pepper ')
            short_name = short_name.replace('Potato___', 'Potato ')
            short_name = short_name.replace('Tomato_', '')
            short_name = short_name.replace('__', ' ')
            short_name = short_name.replace('_', ' ')
            if len(short_name) > 25:
                short_name = short_name[:22] + '...'
            short_names.append(short_name)
        
        print(f"📝 Class names (shortened): {short_names}")
        
        # Create the heatmap
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=short_names, yticklabels=short_names,
                    cbar_kws={'shrink': 0.8}, annot_kws={'size': 10})
        
        plt.title('Confusion Matrix (11x11)', fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.tight_layout()
        plt.savefig('evaluation_results/confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Confusion matrix saved")
        
        # 3. Detailed metrics table
        print("📋 Creating detailed metrics table...")
        plt.figure(figsize=(16, 10))
        metrics_data = []
        
        for class_name in class_names:
            if class_name in results['classification_report']:
                metrics = results['classification_report'][class_name]
                metrics_data.append([
                    class_name,
                    f"{metrics['precision']:.4f}",
                    f"{metrics['recall']:.4f}", 
                    f"{metrics['f1-score']:.4f}",
                    f"{results['class_accuracy'].get(class_name, 0):.4f}",
                    f"{int(metrics['support'])}"
                ])
        
        # Add weighted averages
        if 'weighted avg' in results['classification_report']:
            metrics = results['classification_report']['weighted avg']
            metrics_data.append([
                'WEIGHTED AVG',
                f"{metrics['precision']:.4f}",
                f"{metrics['recall']:.4f}", 
                f"{metrics['f1-score']:.4f}",
                f"{results['overall_accuracy']:.4f}",
                f"{results['total_test_images']}"
            ])
        
        # Create table
        fig, ax = plt.subplots(figsize=(16, 12))
        ax.axis('tight')
        ax.axis('off')
        
        table = ax.table(cellText=metrics_data,
                        colLabels=['Class', 'Precision', 'Recall', 'F1-Score', 'Accuracy', 'Support'],
                        cellLoc='center',
                        loc='center',
                        colColours=['#2E86AB'] * 6)
        
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.8)
        
        # Style the header and last row
        for i in range(6):
            table[(0, i)].set_facecolor('#2E86AB')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        if metrics_data:
            last_row = len(metrics_data)
            for i in range(6):
                table[(last_row, i)].set_facecolor('#A23B72')
                table[(last_row, i)].set_text_props(weight='bold', color='white')
        
        plt.title('Detailed Classification Metrics (11 Classes)', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig('evaluation_results/detailed_metrics.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Detailed metrics table saved")

        print("✅ All visualizations generated successfully!")
        
    except Exception as e:
        print(f"❌ Error generating visualizations: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    evaluate_model_on_test_dataset()