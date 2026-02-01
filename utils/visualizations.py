import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
from sklearn.metrics import confusion_matrix
import base64
from io import BytesIO

def fig_to_html(fig):
    """Convert plotly figure to HTML string"""
    return fig.to_html(include_plotlyjs='cdn', div_id="plotly-chart")

def create_confusion_matrix_plot(y_true, y_pred, class_names):
    """Create interactive confusion matrix plot"""
    cm = confusion_matrix(y_true, y_pred)
    
    fig = px.imshow(
        cm,
        text_auto=True,
        aspect="auto",
        x=class_names,
        y=class_names,
        title="Confusion Matrix",
        color_continuous_scale='Blues'
    )
    
    fig.update_layout(
        xaxis_title='Predicted Label',
        yaxis_title='True Label',
        width=600,
        height=500
    )
    
    return fig_to_html(fig)

def create_metrics_radar(metrics):
    """Create radar chart for metrics"""
    # Filter metrics for radar chart
    radar_metrics = {k: v for k, v in metrics.items() if k in ['accuracy', 'precision', 'recall', 'f1_score']}
    
    categories = list(radar_metrics.keys())
    values = list(radar_metrics.values())
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=values,
        theta=categories,
        fill='toself',
        name='Model Performance'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )),
        showlegend=False,
        title="Model Performance Metrics",
        width=500,
        height=400
    )
    
    return fig_to_html(fig)

def create_training_history_plot(history_data=None):
    """Create training history plot"""
    if history_data and hasattr(history_data, 'history'):
        # If we have actual Keras history object
        history = history_data.history
        epochs = range(1, len(history['accuracy']) + 1)
        
        fig = make_subplots(rows=1, cols=2, subplot_titles=('Model Accuracy', 'Model Loss'))
        
        # Accuracy plot
        fig.add_trace(
            go.Scatter(x=list(epochs), y=history['accuracy'], name='Train Accuracy', line=dict(color='blue')),
            row=1, col=1
        )
        if 'val_accuracy' in history:
            fig.add_trace(
                go.Scatter(x=list(epochs), y=history['val_accuracy'], name='Val Accuracy', line=dict(color='red')),
                row=1, col=1
            )
        
        # Loss plot
        fig.add_trace(
            go.Scatter(x=list(epochs), y=history['loss'], name='Train Loss', line=dict(color='blue')),
            row=1, col=2
        )
        if 'val_loss' in history:
            fig.add_trace(
                go.Scatter(x=list(epochs), y=history['val_loss'], name='Val Loss', line=dict(color='red')),
                row=1, col=2
            )
        
        fig.update_layout(height=400, showlegend=True, title_text="Training History")
        
    else:
        # Create sample data for demonstration
        epochs = list(range(1, 21))
        train_acc = [0.4 + 0.03*i for i in range(20)]
        val_acc = [0.35 + 0.028*i for i in range(20)]
        train_loss = [1.0 - 0.04*i for i in range(20)]
        val_loss = [1.1 - 0.038*i for i in range(20)]
        
        fig = make_subplots(rows=1, cols=2, subplot_titles=('Model Accuracy', 'Model Loss'))
        
        fig.add_trace(
            go.Scatter(x=epochs, y=train_acc, name='Train Accuracy', line=dict(color='blue')),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(x=epochs, y=val_acc, name='Val Accuracy', line=dict(color='red')),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(x=epochs, y=train_loss, name='Train Loss', line=dict(color='blue')),
            row=1, col=2
        )
        fig.add_trace(
            go.Scatter(x=epochs, y=val_loss, name='Val Loss', line=dict(color='red')),
            row=1, col=2
        )
        
        fig.update_layout(height=400, showlegend=True, title_text="Training History")
    
    return fig_to_html(fig)

def create_metrics_bar_chart(metrics):
    """Create bar chart for metrics"""
    # Filter main metrics
    main_metrics = {k: v for k, v in metrics.items() if k in ['accuracy', 'precision', 'recall', 'f1_score']}
    
    fig = px.bar(
        x=list(main_metrics.keys()),
        y=list(main_metrics.values()),
        title="Model Performance Metrics",
        labels={'x': 'Metric', 'y': 'Score'},
        color=list(main_metrics.values()),
        color_continuous_scale='Viridis'
    )
    
    fig.update_layout(
        yaxis_range=[0, 1],
        width=600,
        height=400
    )
    
    return fig_to_html(fig)

def create_feature_importance_plot(feature_names, importance_scores):
    """Create feature importance plot"""
    fig = px.bar(
        x=importance_scores,
        y=feature_names,
        orientation='h',
        title="Feature Importance",
        labels={'x': 'Importance', 'y': 'Features'},
        color=importance_scores,
        color_continuous_scale='Blues'
    )
    
    fig.update_layout(
        width=600,
        height=400
    )
    
    return fig_to_html(fig)

def create_class_distribution_plot(class_names, class_counts):
    """Create class distribution plot"""
    fig = px.pie(
        values=class_counts,
        names=class_names,
        title="Class Distribution in Dataset"
    )
    
    fig.update_layout(
        width=500,
        height=400
    )
    
    return fig_to_html(fig)