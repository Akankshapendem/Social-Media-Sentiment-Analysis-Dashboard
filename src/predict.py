"""
Prediction and Inference Module for Social Media Sentiment Analysis
Handles real-time sentiment prediction and batch processing
"""

import pandas as pd
import numpy as np
import pickle
import re
from typing import List, Dict, Tuple, Union
import warnings
warnings.filterwarnings('ignore')

class SentimentPredictor:
    """
    Real-time sentiment prediction class
    """
    
    def __init__(self, model_path: str = "../models/sentiment_model.pkl"):
        self.model = None
        self.tfidf_vectorizer = None
        self.count_vectorizer = None
        self.scaler = None
        self.label_encoder = None
        self.feature_engineer = None
        
        # Load model and dependencies
        self.load_model(model_path)
        self.load_dependencies()
    
    def load_model(self, model_path: str):
        """Load the trained sentiment model"""
        try:
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            print(f"Model loaded from {model_path}")
        except FileNotFoundError:
            print(f"Model file not found at {model_path}")
            print("Please train the model first using train_model.py")
    
    def load_dependencies(self):
        """Load necessary preprocessing dependencies"""
        try:
            # Load vectorizers
            with open("../models/feature_engineering_tfidf.pkl", 'rb') as f:
                self.tfidf_vectorizer = pickle.load(f)
            
            with open("../models/feature_engineering_count.pkl", 'rb') as f:
                self.count_vectorizer = pickle.load(f)
            
            # Load scaler and label encoder
            with open("../models/feature_engineering_scaler.pkl", 'rb') as f:
                self.scaler = pickle.load(f)
            
            with open("../models/feature_engineering_label_encoder.pkl", 'rb') as f:
                self.label_encoder = pickle.load(f)
            
            print("Dependencies loaded successfully")
            
        except FileNotFoundError as e:
            print(f"Dependencies not found: {e}")
            print("Please run feature_engineering.py first")
    
    def preprocess_text(self, text: str) -> str:
        """
        Quick preprocessing for single text prediction
        """
        if not isinstance(text, str):
            text = str(text)
        
        # Basic cleaning
        text = text.lower()
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'@\w+|#', '', text)
        text = re.sub(r'<.*?>', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        text = re.sub(r'\d+', '', text)
        text = re.sub(r'[^\w\s]', '', text)
        
        return text
    
    def extract_basic_features(self, text: str) -> Dict:
        """
        Extract basic features for prediction
        """
        features = {}
        
        # Basic text statistics
        features['char_count'] = len(text)
        features['word_count'] = len(text.split())
        features['avg_word_length'] = np.mean([len(word) for word in text.split()]) if text.split() else 0
        
        # Punctuation and special characters
        features['exclamation_count'] = text.count('!')
        features['question_count'] = text.count('?')
        features['uppercase_count'] = sum(1 for c in text if c.isupper())
        
        # Emoji detection
        emoji_pattern = re.compile(
            "["
            "\U0001F600-\U0001F64F"
            "\U0001F300-\U0001F5FF"
            "\U0001F680-\U0001F6FF"
            "\U0001F1E0-\U0001F1FF"
            "\U00002702-\U000027B0"
            "\U000024C2-\U0001F251"
            "]+"
        )
        features['emoji_count'] = len(emoji_pattern.findall(text))
        
        # Simple sentiment indicators
        positive_words = {'good', 'great', 'excellent', 'amazing', 'awesome', 'love', 'best'}
        negative_words = {'bad', 'terrible', 'awful', 'horrible', 'hate', 'worst', 'poor'}
        
        words = text.lower().split()
        features['positive_word_count'] = sum(1 for word in words if word in positive_words)
        features['negative_word_count'] = sum(1 for word in words if word in negative_words)
        
        # Additional features
        features['negation_count'] = sum(1 for word in words if word in {'not', 'no', 'never', 'none'})
        features['sentiment_ratio'] = (features['positive_word_count'] - features['negative_word_count']) / (features['positive_word_count'] + features['negative_word_count'] + 1)
        features['unique_word_count'] = len(set(words))
        features['lexical_diversity'] = features['unique_word_count'] / (features['word_count'] + 1)
        features['punctuation_ratio'] = (features['exclamation_count'] + features['question_count']) / (features['char_count'] + 1)
        features['capitalization_ratio'] = features['uppercase_count'] / (features['char_count'] + 1)
        
        # Calculated sentiment
        total_sentiment = features['positive_word_count'] - features['negative_word_count']
        features['calculated_sentiment'] = total_sentiment / (features['positive_word_count'] + features['negative_word_count'] + 1)
        features['has_positive_emotion'] = int(features['positive_word_count'] > 0)
        features['has_negative_emotion'] = int(features['negative_word_count'] > 0)
        features['has_mixed_emotion'] = int(features['positive_word_count'] > 0 and features['negative_word_count'] > 0)
        
        # Default engagement features (for single predictions)
        features['log_likes'] = 0
        features['log_shares'] = 0
        features['log_comments'] = 0
        features['log_engagement'] = 0
        
        # Default platform features (for single predictions)
        platform_features = ['platform_Twitter', 'platform_Instagram', 'platform_Facebook', 
                            'platform_LinkedIn', 'platform_Reddit', 'platform_TikTok']
        for feature in platform_features:
            features[feature] = 0
        
        # TextBlob features (simplified)
        features['textblob_polarity'] = 0
        features['textblob_subjectivity'] = 0
        
        return features
    
    def prepare_features(self, text: str) -> np.ndarray:
        """
        Prepare features for single text prediction
        """
        # Preprocess text
        processed_text = self.preprocess_text(text)
        
        # Extract basic features
        features = self.extract_basic_features(text)
        
        # Define feature order (must match training)
        numerical_features = [
            'char_count', 'word_count', 'avg_word_length',
            'exclamation_count', 'question_count', 'uppercase_count',
            'emoji_count', 'textblob_polarity', 'textblob_subjectivity',
            'positive_word_count', 'negative_word_count', 'negation_count',
            'sentiment_ratio', 'unique_word_count', 'lexical_diversity',
            'punctuation_ratio', 'capitalization_ratio',
            'calculated_sentiment', 'has_positive_emotion',
            'has_negative_emotion', 'has_mixed_emotion',
            'log_likes', 'log_shares', 'log_comments', 'log_engagement'
        ]
        
        # Add platform features
        platform_features = ['platform_Twitter', 'platform_Instagram', 'platform_Facebook', 
                            'platform_LinkedIn', 'platform_Reddit', 'platform_TikTok']
        numerical_features.extend(platform_features)
        
        # Create numerical feature array
        numerical_array = np.array([[features[feat] for feat in numerical_features]])
        
        # Scale numerical features
        numerical_scaled = self.scaler.transform(numerical_array)
        
        # Create vectorized features
        tfidf_features = self.tfidf_vectorizer.transform([processed_text])
        count_features = self.count_vectorizer.transform([processed_text])
        
        # Combine all features
        combined_features = np.hstack([
            numerical_scaled, 
            tfidf_features.toarray(), 
            count_features.toarray()
        ])
        
        return combined_features
    
    def predict_sentiment(self, text: str) -> Dict:
        """
        Predict sentiment for a single text
        """
        if self.model is None:
            return {"error": "Model not loaded"}
        
        try:
            # Prepare features
            features = self.prepare_features(text)
            
            # Make prediction
            prediction = self.model.predict(features)[0]
            probabilities = self.model.predict_proba(features)[0]
            
            # Convert to original labels
            predicted_label = self.label_encoder.inverse_transform([prediction])[0]
            
            # Create probability dictionary
            class_probabilities = {}
            for i, class_name in enumerate(self.label_encoder.classes_):
                class_probabilities[class_name] = float(probabilities[i])
            
            # Determine confidence
            confidence = float(max(probabilities))
            
            return {
                "text": text,
                "predicted_sentiment": predicted_label,
                "confidence": confidence,
                "probabilities": class_probabilities,
                "prediction_id": f"pred_{hash(text) % 1000000}"
            }
            
        except Exception as e:
            return {"error": f"Prediction failed: {str(e)}"}
    
    def predict_batch(self, texts: List[str]) -> List[Dict]:
        """
        Predict sentiment for multiple texts
        """
        results = []
        
        for i, text in enumerate(texts):
            result = self.predict_sentiment(text)
            result["batch_index"] = i
            results.append(result)
        
        return results
    
    def analyze_sentiment_trends(self, texts: List[str]) -> Dict:
        """
        Analyze sentiment trends across multiple texts
        """
        predictions = self.predict_batch(texts)
        
        # Count sentiments
        sentiment_counts = {}
        total_confidence = 0
        valid_predictions = 0
        
        for pred in predictions:
            if "error" not in pred:
                sentiment = pred["predicted_sentiment"]
                sentiment_counts[sentiment] = sentiment_counts.get(sentiment, 0) + 1
                total_confidence += pred["confidence"]
                valid_predictions += 1
        
        # Calculate statistics
        total_texts = len(texts)
        avg_confidence = total_confidence / valid_predictions if valid_predictions > 0 else 0
        
        # Determine dominant sentiment
        dominant_sentiment = max(sentiment_counts.keys(), key=sentiment_counts.get) if sentiment_counts else "neutral"
        
        return {
            "total_texts": total_texts,
            "valid_predictions": valid_predictions,
            "sentiment_distribution": sentiment_counts,
            "dominant_sentiment": dominant_sentiment,
            "average_confidence": avg_confidence,
            "sentiment_percentages": {
                sentiment: (count / total_texts) * 100 
                for sentiment, count in sentiment_counts.items()
            }
        }
    
    def get_feature_importance(self, text: str, top_n: int = 10) -> Dict:
        """
        Get feature importance for a specific prediction (if supported)
        """
        if not hasattr(self.model, 'feature_importances_'):
            return {"error": "Feature importance not available for this model"}
        
        try:
            # Prepare features
            features = self.prepare_features(text)
            
            # Get feature importances
            importances = self.model.feature_importances_
            
            # Get feature names (simplified)
            feature_names = [f"feature_{i}" for i in range(len(importances))]
            
            # Get top features
            top_indices = np.argsort(importances)[-top_n:][::-1]
            top_features = {
                feature_names[i]: float(importances[i]) 
                for i in top_indices
            }
            
            return {
                "text": text,
                "top_features": top_features,
                "total_features": len(importances)
            }
            
        except Exception as e:
            return {"error": f"Feature importance extraction failed: {str(e)}"}

class BatchProcessor:
    """
    Batch processing for large datasets
    """
    
    def __init__(self, predictor: SentimentPredictor):
        self.predictor = predictor
    
    def process_csv(self, input_path: str, output_path: str, text_column: str = 'text'):
        """
        Process sentiment analysis for entire CSV file
        """
        try:
            # Load data
            df = pd.read_csv(input_path)
            print(f"Loaded {len(df)} records from {input_path}")
            
            # Check if text column exists
            if text_column not in df.columns:
                print(f"Text column '{text_column}' not found. Available columns: {list(df.columns)}")
                return
            
            # Process predictions
            print("Processing sentiments...")
            predictions = []
            
            for i, text in enumerate(df[text_column]):
                if i % 100 == 0:
                    print(f"Processed {i}/{len(df)} records")
                
                result = self.predictor.predict_sentiment(str(text))
                predictions.append(result)
            
            # Extract prediction results
            df['predicted_sentiment'] = [pred.get('predicted_sentiment', 'error') for pred in predictions]
            df['confidence'] = [pred.get('confidence', 0) for pred in predictions]
            df['positive_probability'] = [pred.get('probabilities', {}).get('positive', 0) for pred in predictions]
            df['negative_probability'] = [pred.get('probabilities', {}).get('negative', 0) for pred in predictions]
            df['neutral_probability'] = [pred.get('probabilities', {}).get('neutral', 0) for pred in predictions]
            
            # Save results
            df.to_csv(output_path, index=False)
            print(f"Results saved to {output_path}")
            
            # Print summary
            sentiment_counts = df['predicted_sentiment'].value_counts()
            print("\nSentiment Distribution:")
            for sentiment, count in sentiment_counts.items():
                percentage = (count / len(df)) * 100
                print(f"{sentiment}: {count} ({percentage:.1f}%)")
            
        except Exception as e:
            print(f"Error processing CSV: {str(e)}")

def main():
    """Main function for testing prediction functionality"""
    
    # Initialize predictor
    predictor = SentimentPredictor()
    
    # Test single prediction
    test_texts = [
        "I absolutely love this new phone! The camera is amazing! 😊",
        "This is the worst customer service I've ever experienced. So frustrating! 😡",
        "The product works as expected. Nothing special, just okay. 😐",
        "Can't believe how good this is! Highly recommend to everyone! 🎉",
        "Terrible quality, broke after just one day. Waste of money! 💔"
    ]
    
    print("Testing single predictions:")
    print("=" * 50)
    
    for text in test_texts:
        result = predictor.predict_sentiment(text)
        print(f"\nText: {text}")
        if "error" not in result:
            print(f"Predicted: {result['predicted_sentiment']} (Confidence: {result['confidence']:.3f})")
            print(f"Probabilities: {result['probabilities']}")
        else:
            print(f"Error: {result['error']}")
    
    # Test batch prediction
    print("\n\nTesting batch prediction:")
    print("=" * 50)
    
    batch_results = predictor.predict_batch(test_texts)
    for result in batch_results:
        print(f"Text {result['batch_index']}: {result['predicted_sentiment']} ({result['confidence']:.3f})")
    
    # Test sentiment analysis
    print("\n\nTesting sentiment trend analysis:")
    print("=" * 50)
    
    trend_analysis = predictor.analyze_sentiment_trends(test_texts)
    print(f"Total texts: {trend_analysis['total_texts']}")
    print(f"Dominant sentiment: {trend_analysis['dominant_sentiment']}")
    print(f"Average confidence: {trend_analysis['average_confidence']:.3f}")
    print("Sentiment percentages:")
    for sentiment, percentage in trend_analysis['sentiment_percentages'].items():
        print(f"  {sentiment}: {percentage:.1f}%")

if __name__ == "__main__":
    main()
