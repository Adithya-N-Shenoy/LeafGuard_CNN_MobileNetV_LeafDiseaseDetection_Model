from flask import Flask, render_template, request, jsonify, redirect, url_for, session

import tensorflow as tf
import numpy as np
import cv2
import os
from werkzeug.utils import secure_filename
import google.generativeai as genai
import json
import base64
from pathlib import Path
import time
import pandas as pd
from datetime import datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
import base64

app = Flask(__name__)
app.config.from_object('config.Config')
app.secret_key = 'your-secret-key-here'

# Global variables
model = None
class_names = []
model_metadata = {}
analytics_data = {
    'total_predictions': 0,
    'correct_predictions': 0,
    'user_feedback': [],
    'confusion_matrix': np.zeros((2, 2)),
    'disease_stats': {}
}

def safe_round(value, decimals=2):
    """Safely round a value, handling None and conversion errors"""
    if value is None:
        return 0.0
    try:
        return round(float(value), decimals)
    except (ValueError, TypeError):
        return 0.0

# Add this function to Jinja2 template globals
@app.context_processor
def utility_processor():
    return dict(safe_round=safe_round)

def load_model():
    """Load the trained model and metadata"""
    global model, class_names, model_metadata
    
    try:
        model_path = Path('models/leaf_disease_model.h5')
        if model_path.exists():
            model = tf.keras.models.load_model(str(model_path))
            print("✅ Model loaded successfully!")
        else:
            print("❌ Model file not found")
            return False
        
        metadata_path = Path('models/model_metadata.json')
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                model_metadata = json.load(f)
            class_names = model_metadata.get('class_names', [])
            print(f"✅ Loaded {len(class_names)} classes")
        else:
            class_names = ['healthy', 'diseased']
        
        return True
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def predict_leaf_disease(image_path):
    """Predict leaf disease from image"""
    try:
        img_size = tuple(model_metadata.get('img_size', [224, 224]))
        
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError("Could not read image")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, img_size)
        image = image / 255.0
        processed_image = np.expand_dims(image, axis=0)
        
        predictions = model.predict(processed_image, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = np.max(predictions[0])
        
        if predicted_class_idx < len(class_names):
            predicted_class = class_names[predicted_class_idx]
        else:
            predicted_class = f"Class_{predicted_class_idx}"
        
        all_predictions = {}
        for i, class_name in enumerate(class_names):
            if i < len(predictions[0]):
                conf = float(predictions[0][i])
                if conf > 0.01:
                    all_predictions[class_name] = conf
        
        all_predictions = dict(sorted(all_predictions.items(), 
                                    key=lambda x: x[1], reverse=True))
        
        analytics_data['total_predictions'] += 1
        
        return predicted_class, confidence, all_predictions
    except Exception as e:
        print(f"❌ Prediction error: {e}")
        return "Error", 0.0, {}

def get_gemini_analysis(disease_name, confidence):
    """Get comprehensive analysis from Gemini AI"""
    try:
        if (not hasattr(app.config, 'GEMINI_API_KEY') or 
            not app.config['GEMINI_API_KEY']):
            return get_fallback_analysis(disease_name)
        
        genai.configure(api_key=app.config['GEMINI_API_KEY'])
        
        model = genai.GenerativeModel('gemini-1.5-flash')
        
        prompt = f"""
        As an expert plant pathologist, analyze this plant disease detection:
        
        DETECTED DISEASE: {disease_name}
        CONFIDENCE LEVEL: {confidence:.1%}
        
        Please provide a comprehensive analysis with these exact sections:
        
        DISEASE CONFIRMATION:
        - Verify if this is likely correct based on the confidence level
        - List key visual symptoms to look for
        - Common plants affected
        
        IMMEDIATE TREATMENT:
        - Step-by-step remedies to apply now
        - Organic treatment options
        - Chemical treatments (if severe)
        - Application methods and frequency
        
        PREVENTION STRATEGIES:
        - Cultural practices to prevent spread
        - Environmental modifications
        - Resistant varieties to consider
        - Sanitation measures
        
        SAFETY PRECAUTIONS:
        - Protective equipment needed
        - Environmental precautions
        - Storage and disposal guidelines
        
        Make it practical, actionable, and easy to understand for farmers and gardeners.
        Focus specifically on {disease_name}.
        """
        
        response = model.generate_content(prompt)
        
        if response and hasattr(response, 'text'):
            return response.text
        else:
            return get_fallback_analysis(disease_name)
        
    except Exception as e:
        print(f"Gemini API error: {e}")
        return get_fallback_analysis(disease_name)

def get_fallback_analysis(disease_name):
    """Provide fallback analysis when Gemini fails"""
    return f"""
    DISEASE CONFIRMATION:
    Detected: {disease_name}
    Please verify with local agricultural expert for confirmation.
    
    IMMEDIATE TREATMENT:
    1. Remove and destroy severely infected leaves
    2. Apply neem oil solution (2ml per liter water) every 7 days
    3. Ensure proper air circulation around plants
    4. Avoid overhead watering to prevent spread
    
    PREVENTION STRATEGIES:
    - Plant disease-resistant varieties
    - Maintain proper spacing between plants
    - Water at soil level, not on leaves
    - Regular monitoring for early detection
    
    SAFETY PRECAUTIONS:
    - Wear gloves when handling infected plants
    - Wash hands thoroughly after treatment
    - Store treatments away from children and pets
    """

def update_confusion_matrix(user_verified):
    """Update confusion matrix based on user feedback with simplified logic"""
    try:
        print(f"🔄 Updating confusion matrix...")
        print(f"📝 User Verified: {user_verified}")
        
        # Ensure confusion matrix is properly initialized
        if analytics_data['confusion_matrix'].shape != (2, 2):
            analytics_data['confusion_matrix'] = np.zeros((2, 2), dtype=int)
        
        # SIMPLIFIED LOGIC: Only update TP or FP based on user feedback
        if user_verified:
            # User says prediction is CORRECT - Increment TP
            analytics_data['confusion_matrix'][1][1] += 1  # TP
            analytics_data['correct_predictions'] += 1
            print(f"✅ True Positive (TP) added - User confirmed prediction is correct")
        else:
            # User says prediction is INCORRECT - Increment FP  
            analytics_data['confusion_matrix'][0][1] += 1  # FP
            print(f"❌ False Positive (FP) added - User said prediction is incorrect")
        
        print(f"📊 Updated Confusion Matrix:")
        print(f"   [TN: {analytics_data['confusion_matrix'][0][0]}, FP: {analytics_data['confusion_matrix'][0][1]}]")
        print(f"   [FN: {analytics_data['confusion_matrix'][1][0]}, TP: {analytics_data['confusion_matrix'][1][1]}]")
        
        # Save updated analytics
        save_analytics_data()
        print(f"💾 Analytics data saved")
        
    except Exception as e:
        print(f"❌ Error updating confusion matrix: {e}")
        import traceback
        traceback.print_exc()
        
def save_analytics_data():
    """Save analytics data to file"""
    try:
        analytics_path = Path('data/analytics.json')
        analytics_path.parent.mkdir(parents=True, exist_ok=True)
        
        analytics_to_save = analytics_data.copy()
        analytics_to_save['confusion_matrix'] = analytics_data['confusion_matrix'].tolist()
        
        with open(analytics_path, 'w') as f:
            json.dump(analytics_to_save, f, indent=2)
    except Exception as e:
        print(f"Error saving analytics: {e}")

def load_analytics_data():
    """Load analytics data from file"""
    global analytics_data
    try:
        analytics_path = Path('data/analytics.json')
        if analytics_path.exists():
            with open(analytics_path, 'r') as f:
                loaded_data = json.load(f)
            
            if 'confusion_matrix' in loaded_data:
                loaded_data['confusion_matrix'] = np.array(loaded_data['confusion_matrix'])
            
            analytics_data.update(loaded_data)
    except Exception as e:
        print(f"Error loading analytics: {e}")

def create_confusion_matrix_plot():
    """Create confusion matrix visualization with proper data handling"""
    try:
        plt.figure(figsize=(8, 6))
        
        # Get the confusion matrix data
        cm = analytics_data['confusion_matrix']
        
        # Ensure we have a 2x2 matrix
        if cm.shape != (2, 2):
            cm = np.zeros((2, 2))
        
        # Create labels
        labels = ['Healthy', 'Diseased']
        
        # Create the heatmap
        sns.heatmap(cm, 
                   annot=True, 
                   fmt='d',  # Integer format for counts
                   cmap='Blues',
                   xticklabels=labels, 
                   yticklabels=labels,
                   cbar=True,
                   annot_kws={"size": 14, "weight": "bold"})
        
        plt.title('Confusion Matrix - Model Performance', 
                 fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
        plt.ylabel('True Label', fontsize=12, fontweight='bold')
        
        # Improve layout
        plt.tight_layout()
        
        # Save to buffer
        buffer = BytesIO()
        plt.savefig(buffer, 
                   format='png', 
                   bbox_inches='tight', 
                   dpi=100,
                   facecolor='none',
                   edgecolor='none',
                   transparent=True)
        buffer.seek(0)
        
        # Convert to base64
        image_png = buffer.getvalue()
        buffer.close()
        graphic = base64.b64encode(image_png).decode('utf-8')
        
        plt.close()
        
        return f"data:image/png;base64,{graphic}"
        
    except Exception as e:
        print(f"❌ Error creating confusion matrix: {e}")
        print(f"📊 Confusion matrix data: {analytics_data['confusion_matrix']}")
        print(f"📊 Shape: {analytics_data['confusion_matrix'].shape}")
        return None

def create_performance_radar():
    """Create radar chart for performance metrics"""
    try:
        # Calculate metrics
        cm = analytics_data['confusion_matrix']
        if cm.shape != (2, 2):
            cm = np.zeros((2, 2))
        
        tp, fp, fn, tn = cm[1][1], cm[0][1], cm[1][0], cm[0][0]
        total = tp + fp + fn + tn
        
        if total > 0:
            accuracy = (tp + tn) / total
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        else:
            accuracy = precision = recall = f1_score = specificity = 0
        
        # Create radar chart
        categories = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Specificity']
        values = [accuracy, precision, recall, f1_score, specificity]
        
        # Complete the circle
        values += values[:1]
        categories += [categories[0]]
        
        angles = np.linspace(0, 2*np.pi, len(categories)-1, endpoint=False).tolist()
        angles += angles[:1]
        
        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
        
        # Plot the data
        ax.plot(angles, values, 'o-', linewidth=2, label='Performance', color='#00ff88')
        ax.fill(angles, values, alpha=0.25, color='#00ff88')
        
        # Add category labels
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories[:-1], fontsize=12)
        
        # Set y-axis limits
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['20%', '40%', '60%', '80%', '100%'], fontsize=10)
        ax.grid(True)
        
        # Add title
        plt.title('Model Performance Radar', size=16, fontweight='bold', pad=20)
        
        # Set dark background
        fig.patch.set_facecolor('none')
        ax.set_facecolor('none')
        
        # Save to buffer
        buffer = BytesIO()
        plt.savefig(buffer, format='png', bbox_inches='tight', dpi=100, 
                   facecolor='none', edgecolor='none', transparent=True)
        buffer.seek(0)
        image_png = buffer.getvalue()
        buffer.close()
        
        graphic = base64.b64encode(image_png).decode('utf-8')
        plt.close()
        
        return f"data:image/png;base64,{graphic}"
        
    except Exception as e:
        print(f"Error creating radar chart: {e}")
        return None

def create_training_history_plot():
    """Create training history visualization"""
    try:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        fig.patch.set_facecolor('none')
        
        # Sample training data (in a real scenario, this would come from model training logs)
        epochs = range(1, 21)
        accuracy = [0.5 + 0.025*i + 0.01*np.random.randn() for i in range(20)]
        loss = [0.8 - 0.03*i + 0.02*np.random.randn() for i in range(20)]
        val_accuracy = [0.45 + 0.02*i + 0.015*np.random.randn() for i in range(20)]
        val_loss = [0.85 - 0.025*i + 0.025*np.random.randn() for i in range(20)]
        
        # Plot accuracy
        ax1.plot(epochs, accuracy, 'b', label='Training Accuracy', linewidth=2)
        ax1.plot(epochs, val_accuracy, 'r', label='Validation Accuracy', linewidth=2)
        ax1.set_title('Model Accuracy', fontweight='bold', color='white')
        ax1.set_xlabel('Epochs', color='white')
        ax1.set_ylabel('Accuracy', color='white')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_facecolor('none')
        
        # Plot loss
        ax2.plot(epochs, loss, 'b', label='Training Loss', linewidth=2)
        ax2.plot(epochs, val_loss, 'r', label='Validation Loss', linewidth=2)
        ax2.set_title('Model Loss', fontweight='bold', color='white')
        ax2.set_xlabel('Epochs', color='white')
        ax2.set_ylabel('Loss', color='white')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_facecolor('none')
        
        # Set colors for all text
        for ax in [ax1, ax2]:
            ax.tick_params(colors='white')
            for text in ax.get_legend().get_texts():
                text.set_color('white')
        
        plt.tight_layout()
        
        # Save to buffer
        buffer = BytesIO()
        plt.savefig(buffer, format='png', bbox_inches='tight', dpi=100, 
                   facecolor='none', edgecolor='none', transparent=True)
        buffer.seek(0)
        image_png = buffer.getvalue()
        buffer.close()
        
        graphic = base64.b64encode(image_png).decode('utf-8')
        plt.close()
        
        return f"data:image/png;base64,{graphic}"
        
    except Exception as e:
        print(f"Error creating training history plot: {e}")
        return None

def create_metrics_plot():
    """Create performance metrics visualization"""
    try:
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
        fig.patch.set_facecolor('none')
        
        # Plot 1: Overall Accuracy
        if analytics_data['total_predictions'] > 0:
            accuracy = (analytics_data['correct_predictions'] / analytics_data['total_predictions']) * 100
        else:
            accuracy = 0
        
        labels = ['Correct', 'Incorrect']
        sizes = [analytics_data['correct_predictions'], 
                max(analytics_data['total_predictions'] - analytics_data['correct_predictions'], 0)]
        colors = ['#51cf66', '#ff6b6b']
        
        ax1.pie([max(s, 0.1) for s in sizes], labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        ax1.set_title('Overall Accuracy', color='white')
        
        # Plot 2: Predictions by Disease
        if analytics_data['disease_stats']:
            diseases = list(analytics_data['disease_stats'].keys())[:5]
            counts = [analytics_data['disease_stats'][d]['count'] for d in diseases]
            ax2.bar(diseases, counts, color='#4ECDC4')
            ax2.set_title('Top Detected Diseases', color='white')
            ax2.tick_params(axis='x', rotation=45, colors='white')
            ax2.tick_params(axis='y', colors='white')
        else:
            ax2.text(0.5, 0.5, 'No data yet', ha='center', va='center', transform=ax2.transAxes, color='white')
            ax2.set_title('Top Detected Diseases', color='white')
        
        # Plot 3: Confidence Distribution
        confidences = [fb.get('confidence', 0) for fb in analytics_data['user_feedback'] if 'confidence' in fb]
        if confidences:
            ax3.hist(confidences, bins=10, alpha=0.7, color='#FF6B6B')
            ax3.set_title('Confidence Distribution', color='white')
            ax3.set_xlabel('Confidence', color='white')
            ax3.set_ylabel('Frequency', color='white')
            ax3.tick_params(colors='white')
        else:
            ax3.text(0.5, 0.5, 'No data yet', ha='center', va='center', transform=ax3.transAxes, color='white')
            ax3.set_title('Confidence Distribution', color='white')
        
        # Plot 4: System Usage
        ax4.text(0.5, 0.5, f'Total Predictions: {analytics_data["total_predictions"]}', 
                ha='center', va='center', transform=ax4.transAxes, fontsize=14, color='white')
        ax4.set_title('System Usage', color='white')
        ax4.axis('off')
        
        # Set background color for all axes
        for ax in [ax1, ax2, ax3, ax4]:
            ax.set_facecolor('none')
        
        plt.tight_layout()
        
        buffer = BytesIO()
        plt.savefig(buffer, format='png', bbox_inches='tight', dpi=100, transparent=True, 
                   facecolor='none', edgecolor='none')
        buffer.seek(0)
        image_png = buffer.getvalue()
        buffer.close()
        
        graphic = base64.b64encode(image_png).decode('utf-8')
        plt.close()
        
        return f"data:image/png;base64,{graphic}"
    except Exception as e:
        print(f"Error creating metrics plot: {e}")
        return None

@app.route('/')
def index():
    # Calculate total predictions from confusion matrix
    cm = analytics_data['confusion_matrix']
    if cm.shape != (2, 2):
        cm = np.zeros((2, 2))
    
    tp, fp, fn, tn = cm[1][1], cm[0][1], cm[1][0], cm[0][0]
    total_predictions = tp + fp + fn + tn
    
    # Prepare data for the template
    template_data = {
        'total_predictions': total_predictions,
        'disease_count': len(analytics_data['disease_stats']),
        'correct_predictions': analytics_data['correct_predictions']
    }
    
    return render_template('index.html', analytics_data=template_data)

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return redirect(request.url)
    
    file = request.files['file']
    if file.filename == '':
        return redirect(request.url)
    
    if file and allowed_file(file.filename):
        try:
            filename = secure_filename(file.filename)
            upload_folder = Path(app.config['UPLOAD_FOLDER'])
            upload_folder.mkdir(exist_ok=True)
            
            filepath = upload_folder / filename
            file.save(str(filepath))
            
            predicted_class, confidence, all_predictions = predict_leaf_disease(str(filepath))
            
            with open(filepath, 'rb') as img_file:
                image_data = base64.b64encode(img_file.read()).decode('utf-8')
            
            result = {
                'predicted_class': predicted_class,
                'confidence': float(confidence),
                'all_predictions': all_predictions,
                'image_data': f"data:image/jpeg;base64,{image_data}",
                'filename': filename,
                'image_path': str(filepath),
                'is_healthy': 'healthy' in predicted_class.lower()
            }
            
            session['last_prediction'] = result
            
            return render_template('results.html', result=result)
            
        except Exception as e:
            print(f"Prediction error: {e}")
            return render_template('error.html', error=str(e))
    
    return redirect(request.url)

@app.route('/analyze-with-gemini', methods=['POST'])
def analyze_with_gemini():
    try:
        image_path = request.form.get('image_path')
        disease_name = request.form.get('disease_name')
        confidence = float(request.form.get('confidence', 0))
        
        gemini_analysis = get_gemini_analysis(disease_name, confidence)
        
        return render_template('gemini_analysis.html',
                             disease_name=disease_name,
                             confidence=confidence,
                             analysis=gemini_analysis,
                             image_path=image_path)
                             
    except Exception as e:
        print(f"Gemini analysis error: {e}")
        return render_template('error.html', error=str(e))

@app.route('/debug-analytics')
def debug_analytics():
    """Debug route to check analytics data"""
    return jsonify({
        'total_predictions': analytics_data['total_predictions'],
        'correct_predictions': analytics_data['correct_predictions'],
        'confusion_matrix': analytics_data['confusion_matrix'].tolist(),
        'disease_stats': analytics_data['disease_stats'],
        'user_feedback_count': len(analytics_data['user_feedback'])
    })
@app.route('/evaluation')
def show_evaluation():
    """Show comprehensive model evaluation results"""
    try:
        results_path = Path('evaluation_results/model_evaluation.json')
        if not results_path.exists():
            return render_template('error.html', error='Evaluation results not found. Run evaluate_model.py first.')
        
        with open(results_path, 'r') as f:
            evaluation_data = json.load(f)
        
        # Prepare data for template
        evaluation_data['overall_accuracy_percent'] = safe_round(evaluation_data['overall_accuracy'] * 100, 2)
        
        # Convert class accuracy to percentages
        for class_name in evaluation_data['class_accuracy']:
            evaluation_data['class_accuracy'][class_name] = safe_round(evaluation_data['class_accuracy'][class_name] * 100, 2)
        
        # Ensure confusion matrix is properly formatted
        if 'confusion_matrix' not in evaluation_data:
            evaluation_data['confusion_matrix'] = []
        
        print(f"📊 Passing confusion matrix with shape: {len(evaluation_data['confusion_matrix'])}x{len(evaluation_data['confusion_matrix'][0]) if evaluation_data['confusion_matrix'] else 0}")
        print(f"🎯 Class names: {evaluation_data['class_names']}")
        
        return render_template('evaluation.html', evaluation=evaluation_data)
        
    except Exception as e:
        print(f"Error loading evaluation: {e}")
        return render_template('error.html', error='Error loading evaluation results.')
    
@app.route('/run-evaluation')
@app.route('/run-evaluation')
def run_evaluation():
    """Trigger model evaluation"""
    try:
        import subprocess
        import sys
        
        # Run the evaluation script
        result = subprocess.run([sys.executable, 'evaluate_model.py'], 
                              capture_output=True, text=True, cwd=os.getcwd())
        
        print(f"Evaluation stdout: {result.stdout}")
        print(f"Evaluation stderr: {result.stderr}")
        
        if result.returncode == 0:
            return jsonify({
                'status': 'success', 
                'message': 'Evaluation completed successfully!',
                'output': result.stdout
            })
        else:
            return jsonify({
                'status': 'error', 
                'message': f'Evaluation failed with return code {result.returncode}',
                'error': result.stderr
            })
            
    except Exception as e:
        print(f"Error running evaluation: {e}")
        return jsonify({
            'status': 'error', 
            'message': f'Error running evaluation: {str(e)}'
        })

@app.route('/submit-feedback', methods=['POST'])
def submit_feedback():
    try:
        data = request.get_json()
        predicted_label = data.get('predicted_label')
        confidence = data.get('confidence')
        user_verified = data.get('user_verified')
        
        print(f"📝 Feedback Received:")
        print(f"   Predicted: {predicted_label}")
        print(f"   Verified: {user_verified}")
        print(f"   Confidence: {confidence}")
        
        # Update confusion matrix with simplified logic
        update_confusion_matrix(user_verified)
        
        # Store user feedback
        feedback_entry = {
            'timestamp': datetime.now().isoformat(),
            'predicted_label': predicted_label,
            'confidence': confidence,
            'user_verified': user_verified
        }
        analytics_data['user_feedback'].append(feedback_entry)
        
        # Keep only last 1000 feedback entries
        if len(analytics_data['user_feedback']) > 1000:
            analytics_data['user_feedback'] = analytics_data['user_feedback'][-1000:]
        
        save_analytics_data()
        
        print(f"✅ Feedback processed successfully")
        print(f"📊 Current stats - Total: {analytics_data['total_predictions']}, Correct: {analytics_data['correct_predictions']}")
        
        return jsonify({
            'status': 'success',
            'message': 'Feedback recorded successfully',
            'total_predictions': analytics_data['total_predictions'],
            'correct_predictions': analytics_data['correct_predictions']
        })
        
    except Exception as e:
        print(f"❌ Feedback submission error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/metrics')
def show_metrics():
    confusion_matrix_plot = create_confusion_matrix_plot()
    metrics_plot = create_metrics_plot()
    performance_radar = create_performance_radar()
    training_plot = create_training_history_plot()
    
    # Calculate metrics safely with CORRECT accuracy formula
    cm = analytics_data['confusion_matrix']
    if cm.shape != (2, 2):
        cm = np.zeros((2, 2))
    
    tp, fp, fn, tn = cm[1][1], cm[0][1], cm[1][0], cm[0][0]
    total_predictions = tp + fp + fn + tn
    
    # FIXED: Correct accuracy calculation using (TP + TN) / (TP + TN + FP + FN)
    if total_predictions > 0:
        accuracy = ((tp + tn) / total_predictions) * 100
        correct_predictions = tp + tn
    else:
        accuracy = 0
        correct_predictions = 0
    
    metrics = {
        'total_predictions': total_predictions,
        'correct_predictions': correct_predictions,
        'accuracy': accuracy,
        'confusion_matrix_plot': confusion_matrix_plot,
        'metrics_plot': metrics_plot,
        'performance_radar': performance_radar,
        'training_plot': training_plot,
        'disease_stats': analytics_data['disease_stats'],
        # Pass confusion matrix data for debugging
        'confusion_matrix_data': analytics_data['confusion_matrix'].tolist()
    }
    
    return render_template('metrics.html', metrics=metrics)

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.errorhandler(404)
def not_found_error(error):
    return render_template('error.html', error='Page not found'), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('error.html', error='Internal server error'), 500

if __name__ == '__main__':
    if load_model():
        load_analytics_data()
        print("🚀 Starting LeafGuard AI Server...")
        print(f"📊 Loaded analytics: {analytics_data['total_predictions']} total predictions")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("❌ Failed to start server - Model not loaded")