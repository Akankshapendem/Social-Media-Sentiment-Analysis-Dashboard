"""
Streamlined Prediction Module for Intermediate Version
Handles real-time sentiment prediction with Random Forest model
"""

import pandas as pd
import numpy as np
import pickle
import re
from typing import List, Dict, Union
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import warnings
warnings.filterwarnings('ignore')

# Download NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

class IntermediateSentimentPredictor:
    """
    Streamlined sentiment predictor for intermediate version
    """
    
    def __init__(self, model_path: str = "../models/intermediate_model.pkl"):
        self.model = None
        self.vectorizer = None
        self.label_encoder = None
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
        # Add social media stopwords
        social_stopwords = {
            'rt', 'retweet', 'via', 'amp', 'http', 'https', 'www',
            'like', 'follow', 'share', 'comment', 'post'
        }
        self.stop_words.update(social_stopwords)
        
        # Load model
        self.load_model(model_path)
    
    def load_model(self, model_path: str):
        """Load trained model and components"""
        try:
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            self.vectorizer = model_data['vectorizer']
            self.label_encoder = model_data['label_encoder']
            
            print("✅ Model loaded successfully!")
            return True
            
        except FileNotFoundError:
            print(f"❌ Model file not found: {model_path}")
            print("Please train the model first using train_model_intermediate.py")
            return False
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return False
    
    def preprocess_text(self, text: str) -> str:
        """Preprocess text for prediction"""
        if not isinstance(text, str):
            text = str(text)
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs, mentions, hashtags
        text = re.sub(r'http\S+|www\S+|@\w+|#', '', text)
        
        # Remove HTML tags and special characters
        text = re.sub(r'<.*?>|[^\w\s]', '', text)
        
        # Remove numbers
        text = re.sub(r'\d+', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and lemmatize
        tokens = [
            self.lemmatizer.lemmatize(token)
            for token in tokens
            if token not in self.stop_words and len(token) > 2
        ]
        
        return ' '.join(tokens)
    
    def extract_features(self, text: str) -> np.ndarray:
        """Extract additional features from text"""
        features = {}
        
        # Basic text features
        features['text_length'] = len(text)
        features['word_count'] = len(text.split())
        features['exclamation_count'] = text.count('!')
        features['question_count'] = text.count('?')
        features['uppercase_count'] = sum(1 for c in text if c.isupper())
        
        # Sentiment-specific features
        positive_words = {'good', 'great', 'excellent', 'amazing', 'love', 'best', 'fantastic'}
        negative_words = {'bad', 'terrible', 'awful', 'worst', 'hate', 'poor', 'disappointing'}
        
        text_lower = text.lower()
        features['positive_word_count'] = sum(1 for word in text_lower.split() if word in positive_words)
        features['negative_word_count'] = sum(1 for word in text_lower.split() if word in negative_words)
        
        return np.array([[
            features['text_length'],
            features['word_count'],
            features['exclamation_count'],
            features['question_count'],
            features['uppercase_count'],
            features['positive_word_count'],
            features['negative_word_count']
        ]])
    
    def predict_sentiment(self, text: str) -> Dict:
        """Predict sentiment for single text"""
        if self.model is None:
            return {
                "error": "Model not loaded",
                "predicted_sentiment": "neutral",
                "confidence": 0.0
            }
        
        try:
            # Preprocess text
            processed_text = self.preprocess_text(text)
            
            # Vectorize text
            X_text = self.vectorizer.transform([processed_text])
            
            # Extract additional features
            X_features = self.extract_features(text)
            
            # Combine features
            from scipy.sparse import hstack
            X = hstack([X_text, X_features])
            
            # Make prediction
            prediction = self.model.predict(X)[0]
            probabilities = self.model.predict_proba(X)[0]
            
            # Convert to original label
            sentiment = self.label_encoder.inverse_transform([prediction])[0]
            confidence = max(probabilities)
            
            # Create probability dictionary
            prob_dict = {}
            for i, label in enumerate(self.label_encoder.classes_):
                prob_dict[label] = float(probabilities[i])
            
            return {
                "text": text,
                "processed_text": processed_text,
                "predicted_sentiment": sentiment,
                "confidence": confidence,
                "probabilities": prob_dict
            }
            
        except Exception as e:
            return {
                "error": f"Prediction failed: {str(e)}",
                "predicted_sentiment": "neutral",
                "confidence": 0.0
            }
    
    def predict_batch(self, texts: List[str]) -> List[Dict]:
        """Predict sentiment for multiple texts"""
        results = []
        
        for i, text in enumerate(texts):
            result = self.predict_sentiment(text)
            result["batch_index"] = i
            results.append(result)
        
        return results
    
    def analyze_sentiment_trends(self, texts: List[str]) -> Dict:
        """Analyze sentiment trends across multiple texts"""
        predictions = self.predict_batch(texts)
        
        # Filter valid predictions
        valid_predictions = [p for p in predictions if 'error' not in p]
        
        if not valid_predictions:
            return {"error": "No valid predictions"}
        
        # Count sentiments
        sentiment_counts = {}
        confidences = []
        
        for pred in valid_predictions:
            sentiment = pred['predicted_sentiment']
            sentiment_counts[sentiment] = sentiment_counts.get(sentiment, 0) + 1
            confidences.append(pred['confidence'])
        
        # Calculate statistics
        total_texts = len(texts)
        avg_confidence = np.mean(confidences)
        
        # Determine dominant sentiment
        dominant_sentiment = max(sentiment_counts.keys(), key=sentiment_counts.get)
        
        return {
            "total_texts": total_texts,
            "valid_predictions": len(valid_predictions),
            "sentiment_distribution": sentiment_counts,
            "dominant_sentiment": dominant_sentiment,
            "average_confidence": avg_confidence,
            "sentiment_percentages": {
                sentiment: (count / total_texts) * 100
                for sentiment, count in sentiment_counts.items()
            }
        }

class BatchProcessor:
    """Batch processing for large datasets"""
    
    def __init__(self, predictor: IntermediateSentimentPredictor):
        self.predictor = predictor
    
    def process_csv(self, input_path: str, output_path: str, text_column: str = 'text'):
        """Process sentiment analysis for CSV file"""
        try:
            # Load data
            df = pd.read_csv(input_path)
            print(f"📁 Loaded {len(df)} records from {input_path}")
            
            # Check if text column exists
            if text_column not in df.columns:
                print(f"❌ Text column '{text_column}' not found")
                print(f"Available columns: {list(df.columns)}")
                return
            
            # Process predictions
            print("🔄 Processing sentiments...")
            predictions = []
            
            for i, text in enumerate(df[text_column]):
                if i % 100 == 0:
                    print(f"Processed {i}/{len(df)} records")
                
                result = self.predictor.predict_sentiment(str(text))
                predictions.append(result)
            
            # Add results to dataframe
            df['predicted_sentiment'] = [p.get('predicted_sentiment', 'error') for p in predictions]
            df['confidence'] = [p.get('confidence', 0) for p in predictions]
            df['positive_probability'] = [p.get('probabilities', {}).get('positive', 0) for p in predictions]
            df['negative_probability'] = [p.get('probabilities', {}).get('negative', 0) for p in predictions]
            df['neutral_probability'] = [p.get('probabilities', {}).get('neutral', 0) for p in predictions]
            
            # Save results
            df.to_csv(output_path, index=False)
            print(f"💾 Results saved to {output_path}")
            
            # Print summary
            sentiment_counts = df['predicted_sentiment'].value_counts()
            print("\n📊 Sentiment Distribution:")
            for sentiment, count in sentiment_counts.items():
                percentage = (count / len(df)) * 100
                print(f"  {sentiment}: {count} ({percentage:.1f}%)")
            
            return df
            
        except Exception as e:
            print(f"❌ Error processing CSV: {e}")
            return None

def main():
    """Test prediction functionality"""
    print("🧪 Testing Intermediate Sentiment Predictor")
    print("=" * 50)
    
    # Initialize predictor
    predictor = IntermediateSentimentPredictor()
    
    if not predictor.model:
        print("❌ Cannot proceed without trained model")
        return
    
    # Test single predictions
    test_texts = [
        "I absolutely love this new phone! The camera is amazing! 📸",
        "Terrible customer service. Waited 2 hours for nothing! 😡",
        "The product works as expected. Nothing special but okay. 😐",
        "Best purchase I've made this year! Highly recommend! 🎉",
        "Poor quality, broke after one week. Waste of money! 💔"
    ]
    
    print("\n🔍 Single Text Predictions:")
    print("-" * 30)
    
    for text in test_texts:
        result = predictor.predict_sentiment(text)
        if 'error' not in result:
            print(f"Text: {text}")
            print(f"Predicted: {result['predicted_sentiment']} (Confidence: {result['confidence']:.3f})")
            print()
        else:
            print(f"Error: {result['error']}")
    
    # Test batch prediction
    print("\n📊 Batch Prediction Test:")
    print("-" * 30)
    
    batch_results = predictor.predict_batch(test_texts)
    for result in batch_results:
        print(f"Text {result['batch_index']}: {result['predicted_sentiment']} ({result['confidence']:.3f})")
    
    # Test sentiment analysis
    print("\n📈 Sentiment Trend Analysis:")
    print("-" * 30)
    
    trend_analysis = predictor.analyze_sentiment_trends(test_texts)
    if 'error' not in trend_analysis:
        print(f"Total texts: {trend_analysis['total_texts']}")
        print(f"Dominant sentiment: {trend_analysis['dominant_sentiment']}")
        print(f"Average confidence: {trend_analysis['average_confidence']:.3f}")
        print("Sentiment percentages:")
        for sentiment, percentage in trend_analysis['sentiment_percentages'].items():
            print(f"  {sentiment}: {percentage:.1f}%")
    
    print("\n✅ Prediction testing completed!")

if __name__ == "__main__":
    main()
