"""
Utility functions for Social Media Sentiment Analysis Dashboard
Common helper functions and utilities
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import json
import pickle
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Optional, Union
import warnings
warnings.filterwarnings('ignore')

def save_json(data: Dict, filepath: str):
    """Save dictionary to JSON file"""
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2, default=str)

def load_json(filepath: str) -> Dict:
    """Load dictionary from JSON file"""
    try:
        with open(filepath, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return {}

def save_pickle(obj, filepath: str):
    """Save object to pickle file"""
    with open(filepath, 'wb') as f:
        pickle.dump(obj, f)

def load_pickle(filepath: str):
    """Load object from pickle file"""
    try:
        with open(filepath, 'rb') as f:
            return pickle.load(f)
    except FileNotFoundError:
        return None

def format_timestamp(timestamp: Union[str, datetime]) -> str:
    """Format timestamp for display"""
    if isinstance(timestamp, str):
        try:
            timestamp = datetime.strptime(timestamp, '%Y-%m-%d %H:%M:%S')
        except ValueError:
            return timestamp
    
    if isinstance(timestamp, datetime):
        return timestamp.strftime('%Y-%m-%d %H:%M:%S')
    
    return str(timestamp)

def clean_text_for_display(text: str, max_length: int = 100) -> str:
    """Clean text for display with length limit"""
    if not isinstance(text, str):
        text = str(text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Truncate if too long
    if len(text) > max_length:
        text = text[:max_length-3] + '...'
    
    return text

def calculate_sentiment_metrics(predictions: List[Dict]) -> Dict:
    """Calculate comprehensive sentiment metrics"""
    if not predictions:
        return {}
    
    # Filter valid predictions
    valid_predictions = [p for p in predictions if 'predicted_sentiment' in p and 'confidence' in p]
    
    if not valid_predictions:
        return {}
    
    # Count sentiments
    sentiment_counts = {}
    confidences = []
    
    for pred in valid_predictions:
        sentiment = pred['predicted_sentiment']
        sentiment_counts[sentiment] = sentiment_counts.get(sentiment, 0) + 1
        confidences.append(pred['confidence'])
    
    # Calculate metrics
    total = len(valid_predictions)
    avg_confidence = np.mean(confidences)
    
    # Sentiment percentages
    sentiment_percentages = {
        sentiment: (count / total) * 100 
        for sentiment, count in sentiment_counts.items()
    }
    
    # Dominant sentiment
    dominant_sentiment = max(sentiment_counts.keys(), key=sentiment_counts.get)
    
    # Confidence distribution
    confidence_stats = {
        'mean': avg_confidence,
        'std': np.std(confidences),
        'min': np.min(confidences),
        'max': np.max(confidences),
        'median': np.median(confidences)
    }
    
    return {
        'total_predictions': total,
        'sentiment_counts': sentiment_counts,
        'sentiment_percentages': sentiment_percentages,
        'dominant_sentiment': dominant_sentiment,
        'confidence_stats': confidence_stats,
        'timestamp': datetime.now().isoformat()
    }

def create_sentiment_report(predictions: List[Dict], title: str = "Sentiment Analysis Report") -> Dict:
    """Create comprehensive sentiment analysis report"""
    metrics = calculate_sentiment_metrics(predictions)
    
    report = {
        'title': title,
        'generated_at': datetime.now().isoformat(),
        'metrics': metrics,
        'predictions_sample': predictions[:5] if predictions else [],
        'recommendations': generate_recommendations(metrics)
    }
    
    return report

def generate_recommendations(metrics: Dict) -> List[str]:
    """Generate recommendations based on sentiment metrics"""
    recommendations = []
    
    if not metrics:
        return ["No data available for recommendations."]
    
    sentiment_percentages = metrics.get('sentiment_percentages', {})
    avg_confidence = metrics.get('confidence_stats', {}).get('mean', 0)
    
    # Sentiment-based recommendations
    positive_pct = sentiment_percentages.get('positive', 0)
    negative_pct = sentiment_percentages.get('negative', 0)
    neutral_pct = sentiment_percentages.get('neutral', 0)
    
    if positive_pct > 60:
        recommendations.append("Strong positive sentiment detected. Consider leveraging this in marketing campaigns.")
    elif negative_pct > 40:
        recommendations.append("High negative sentiment detected. Immediate attention to customer concerns recommended.")
    elif neutral_pct > 50:
        recommendations.append("Mostly neutral sentiment. Consider strategies to increase engagement.")
    
    # Confidence-based recommendations
    if avg_confidence < 0.7:
        recommendations.append("Low average confidence. Consider retraining model with more diverse data.")
    elif avg_confidence > 0.9:
        recommendations.append("High confidence predictions. Model is performing well.")
    
    # General recommendations
    if metrics.get('total_predictions', 0) < 100:
        recommendations.append("Limited sample size. Collect more data for better insights.")
    
    return recommendations

def validate_data_quality(df: pd.DataFrame, text_column: str = 'text') -> Dict:
    """Validate data quality and return quality metrics"""
    quality_report = {
        'total_records': len(df),
        'missing_values': df.isnull().sum().to_dict(),
        'duplicate_records': df.duplicated().sum(),
        'text_quality': {},
        'recommendations': []
    }
    
    # Text quality metrics
    if text_column in df.columns:
        texts = df[text_column].astype(str)
        
        quality_report['text_quality'] = {
            'empty_texts': (texts == '').sum(),
            'very_short_texts': (texts.str.len() < 10).sum(),
            'very_long_texts': (texts.str.len() > 500).sum(),
            'avg_text_length': texts.str.len().mean(),
            'median_text_length': texts.str.len().median()
        }
        
        # Generate recommendations
        if quality_report['text_quality']['empty_texts'] > 0:
            quality_report['recommendations'].append("Remove empty text records.")
        
        if quality_report['text_quality']['very_short_texts'] > len(df) * 0.1:
            quality_report['recommendations'].append("Many very short texts. Consider data quality improvements.")
        
        if quality_report['duplicate_records'] > 0:
            quality_report['recommendations'].append("Remove duplicate records for better analysis.")
    
    return quality_report

def export_results_to_csv(predictions: List[Dict], filepath: str):
    """Export predictions to CSV file"""
    if not predictions:
        return
    
    # Convert to DataFrame
    df = pd.DataFrame(predictions)
    
    # Save to CSV
    df.to_csv(filepath, index=False)
    print(f"Results exported to {filepath}")

def create_summary_statistics(df: pd.DataFrame) -> Dict:
    """Create summary statistics for dataset"""
    summary = {
        'shape': df.shape,
        'columns': list(df.columns),
        'dtypes': df.dtypes.to_dict(),
        'missing_values': df.isnull().sum().to_dict(),
        'numeric_summary': df.describe().to_dict() if len(df.select_dtypes(include=[np.number]).columns) > 0 else {}
    }
    
    return summary

def setup_plotting_style():
    """Setup consistent plotting style"""
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Set default figure size
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10
    plt.rcParams['legend.fontsize'] = 10

def log_activity(activity: str, log_file: str = "activity.log"):
    """Log activity to file"""
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    log_entry = f"[{timestamp}] {activity}\n"
    
    try:
        with open(log_file, 'a') as f:
            f.write(log_entry)
    except Exception as e:
        print(f"Failed to log activity: {e}")

def check_file_exists(filepath: str) -> bool:
    """Check if file exists"""
    import os
    return os.path.exists(filepath)

def create_directory_if_not_exists(directory: str):
    """Create directory if it doesn't exist"""
    import os
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"Created directory: {directory}")

def get_file_size(filepath: str) -> str:
    """Get human-readable file size"""
    import os
    if not os.path.exists(filepath):
        return "File not found"
    
    size = os.path.getsize(filepath)
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"

def benchmark_model_performance(predictions: List[Dict], true_labels: List[str] = None) -> Dict:
    """Benchmark model performance metrics"""
    if not predictions:
        return {}
    
    # Basic metrics
    total_predictions = len(predictions)
    valid_predictions = len([p for p in predictions if 'predicted_sentiment' in p])
    
    metrics = {
        'total_predictions': total_predictions,
        'valid_predictions': valid_predictions,
        'success_rate': valid_predictions / total_predictions if total_predictions > 0 else 0
    }
    
    # If true labels are provided, calculate accuracy metrics
    if true_labels and len(true_labels) == len(predictions):
        predicted_labels = [p.get('predicted_sentiment', 'unknown') for p in predictions]
        
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        metrics.update({
            'accuracy': accuracy_score(true_labels, predicted_labels),
            'precision': precision_score(true_labels, predicted_labels, average='weighted', zero_division=0),
            'recall': recall_score(true_labels, predicted_labels, average='weighted', zero_division=0),
            'f1_score': f1_score(true_labels, predicted_labels, average='weighted', zero_division=0)
        })
    
    return metrics

def generate_sample_data(num_samples: int = 100) -> List[str]:
    """Generate sample social media texts for testing"""
    sample_texts = [
        "I absolutely love this product! It's amazing! 😊",
        "Terrible experience, would not recommend. 😡",
        "It's okay, nothing special but works fine. 😐",
        "Best purchase ever! Highly recommended! 🎉",
        "Poor quality, broke after one use. 💔",
        "Good value for money, satisfied with purchase. 👍",
        "Not what I expected, quite disappointed. 😞",
        "Excellent customer service and fast delivery! 🚀",
        "Average product, overpriced for what it offers. 🤔",
        "Outstanding quality! Worth every penny! 💯"
    ]
    
    # Generate random samples
    import random
    generated_texts = []
    
    for _ in range(num_samples):
        base_text = random.choice(sample_texts)
        # Add some variation
        if random.random() < 0.3:
            base_text += f" #{random.choice(['review', 'product', 'tech', 'experience'])}"
        generated_texts.append(base_text)
    
    return generated_texts

def create_backup(filepath: str, backup_dir: str = "backups"):
    """Create backup of file"""
    import shutil
    import os
    
    if not os.path.exists(filepath):
        return False
    
    create_directory_if_not_exists(backup_dir)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = os.path.basename(filepath)
    backup_path = os.path.join(backup_dir, f"{timestamp}_{filename}")
    
    try:
        shutil.copy2(filepath, backup_path)
        print(f"Backup created: {backup_path}")
        return True
    except Exception as e:
        print(f"Failed to create backup: {e}")
        return False

# Configuration class
class Config:
    """Configuration management for the application"""
    
    def __init__(self, config_file: str = "config.json"):
        self.config_file = config_file
        self.config = self.load_config()
    
    def load_config(self) -> Dict:
        """Load configuration from file"""
        return load_json(self.config_file)
    
    def save_config(self):
        """Save configuration to file"""
        save_json(self.config, self.config_file)
    
    def get(self, key: str, default=None):
        """Get configuration value"""
        return self.config.get(key, default)
    
    def set(self, key: str, value):
        """Set configuration value"""
        self.config[key] = value
        self.save_config()

# Global configuration instance
config = Config()

def main():
    """Test utility functions"""
    print("Testing utility functions...")
    
    # Test data generation
    sample_texts = generate_sample_data(5)
    print(f"Generated {len(sample_texts)} sample texts")
    
    # Test metrics calculation
    sample_predictions = [
        {'predicted_sentiment': 'positive', 'confidence': 0.9, 'text': 'Great product!'},
        {'predicted_sentiment': 'negative', 'confidence': 0.8, 'text': 'Terrible service!'},
        {'predicted_sentiment': 'neutral', 'confidence': 0.6, 'text': 'It is okay.'}
    ]
    
    metrics = calculate_sentiment_metrics(sample_predictions)
    print(f"Calculated metrics: {metrics}")
    
    # Test report generation
    report = create_sentiment_report(sample_predictions, "Test Report")
    print(f"Generated report with {len(report['recommendations'])} recommendations")
    
    print("Utility functions test completed!")

if __name__ == "__main__":
    main()
