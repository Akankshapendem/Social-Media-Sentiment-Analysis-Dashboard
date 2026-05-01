"""
Intermediate Model Training Pipeline
Trains Random Forest model with advanced features for sentiment analysis
"""

import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
from sklearn.preprocessing import LabelEncoder
import re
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

class IntermediateModelTrainer:
    """
    Intermediate model trainer with Random Forest and advanced features
    """
    
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.label_encoder = None
        self.best_params = None
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
        # Add social media specific stopwords
        social_stopwords = {
            'rt', 'retweet', 'via', 'amp', 'http', 'https', 'www',
            'com', 'like', 'follow', 'share', 'comment', 'post'
        }
        self.stop_words.update(social_stopwords)
    
    def preprocess_text(self, text: str) -> str:
        """Preprocess text for training"""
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
    
    def load_data(self, filepath: str) -> pd.DataFrame:
        """Load and preprocess data"""
        try:
            df = pd.read_csv(filepath)
            print(f"Data loaded successfully. Shape: {df.shape}")
            
            # Remove missing values
            df = df.dropna(subset=['text', 'sentiment_label'])
            
            # Preprocess text
            print("Preprocessing text...")
            df['processed_text'] = df['text'].apply(self.preprocess_text)
            
            # Remove empty processed texts
            df = df[df['processed_text'].str.len() > 0]
            
            print(f"Data after preprocessing: {df.shape}")
            return df
            
        except FileNotFoundError:
            print(f"Data file not found: {filepath}")
            return pd.DataFrame()
    
    def create_features(self, df: pd.DataFrame) -> tuple:
        """Create features for training"""
        print("Creating features...")
        
        # Text features
        texts = df['processed_text'].values
        
        # TF-IDF Vectorization
        self.vectorizer = TfidfVectorizer(
            max_features=3000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            stop_words='english'
        )
        
        X_text = self.vectorizer.fit_transform(texts)
        
        # Additional features
        df['text_length'] = df['text'].str.len()
        df['word_count'] = df['text'].str.split().str.len()
        df['exclamation_count'] = df['text'].str.count('!')
        df['question_count'] = df['text'].str.count('?')
        df['uppercase_count'] = df['text'].str.count(r'[A-Z]')
        
        # Sentiment-specific features
        positive_words = {'good', 'great', 'excellent', 'amazing', 'love', 'best', 'fantastic'}
        negative_words = {'bad', 'terrible', 'awful', 'worst', 'hate', 'poor', 'disappointing'}
        
        df['positive_word_count'] = df['text'].str.lower().apply(
            lambda x: sum(1 for word in x.split() if word in positive_words)
        )
        df['negative_word_count'] = df['text'].str.lower().apply(
            lambda x: sum(1 for word in x.split() if word in negative_words)
        )
        
        # Combine features
        numerical_features = [
            'text_length', 'word_count', 'exclamation_count', 
            'question_count', 'uppercase_count', 'positive_word_count', 'negative_word_count'
        ]
        
        X_numerical = df[numerical_features].values
        
        # Combine text and numerical features
        from scipy.sparse import hstack
        X = hstack([X_text, X_numerical])
        
        return X, df['sentiment_label']
    
    def train_model(self, X, y):
        """Train Random Forest model with hyperparameter tuning"""
        print("Training Random Forest model...")
        
        # Encode labels
        self.label_encoder = LabelEncoder()
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
        )
        
        # Hyperparameter grid
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2', None]
        }
        
        # Grid search
        rf = RandomForestClassifier(random_state=42, class_weight='balanced')
        grid_search = GridSearchCV(
            rf, param_grid, cv=3, scoring='accuracy', 
            n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        # Best model
        self.model = grid_search.best_estimator_
        self.best_params = grid_search.best_params_
        
        print(f"Best parameters: {self.best_params}")
        print(f"Best CV score: {grid_search.best_score_:.4f}")
        
        # Evaluate on test set
        y_pred = self.model.predict(X_test)
        
        # Metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        print(f"\nTest Set Results:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        
        # Classification report
        print("\nClassification Report:")
        class_names = self.label_encoder.classes_
        print(classification_report(y_test, y_pred, target_names=class_names))
        
        # Confusion matrix
        self.plot_confusion_matrix(y_test, y_pred, class_names)
        
        # Cross-validation
        cv_scores = cross_val_score(self.model, X_train, y_train, cv=5, scoring='accuracy')
        print(f"\nCross-Validation Scores: {cv_scores}")
        print(f"Mean CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        return accuracy, precision, recall, f1
    
    def plot_confusion_matrix(self, y_true, y_pred, class_names):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        
        # Save plot
        plt.savefig('../outputs/plots/confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_model(self, filepath: str):
        """Save trained model and components"""
        model_data = {
            'model': self.model,
            'vectorizer': self.vectorizer,
            'label_encoder': self.label_encoder,
            'best_params': self.best_params,
            'lemmatizer': self.lemmatizer,
            'stop_words': self.stop_words
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load trained model"""
        try:
            with open(filepath, 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            self.vectorizer = model_data['vectorizer']
            self.label_encoder = model_data['label_encoder']
            self.best_params = model_data.get('best_params', {})
            
            print(f"Model loaded from {filepath}")
            return True
            
        except FileNotFoundError:
            print(f"Model file not found: {filepath}")
            return False
    
    def predict_sentiment(self, text: str) -> dict:
        """Predict sentiment for single text"""
        if self.model is None:
            return {"error": "Model not trained or loaded"}
        
        try:
            # Preprocess text
            processed_text = self.preprocess_text(text)
            
            # Vectorize
            X_text = self.vectorizer.transform([processed_text])
            
            # Additional features
            text_length = len(text)
            word_count = len(text.split())
            exclamation_count = text.count('!')
            question_count = text.count('?')
            uppercase_count = sum(1 for c in text if c.isupper())
            
            positive_words = {'good', 'great', 'excellent', 'amazing', 'love', 'best', 'fantastic'}
            negative_words = {'bad', 'terrible', 'awful', 'worst', 'hate', 'poor', 'disappointing'}
            
            positive_word_count = sum(1 for word in text.lower().split() if word in positive_words)
            negative_word_count = sum(1 for word in text.lower().split() if word in negative_words)
            
            X_numerical = np.array([[
                text_length, word_count, exclamation_count, question_count,
                uppercase_count, positive_word_count, negative_word_count
            ]])
            
            # Combine features
            from scipy.sparse import hstack
            X = hstack([X_text, X_numerical])
            
            # Predict
            prediction = self.model.predict(X)[0]
            probabilities = self.model.predict_proba(X)[0]
            
            # Convert to original label
            sentiment = self.label_encoder.inverse_transform([prediction])[0]
            confidence = max(probabilities)
            
            # Probability dictionary
            prob_dict = {}
            for i, label in enumerate(self.label_encoder.classes_):
                prob_dict[label] = float(probabilities[i])
            
            return {
                'text': text,
                'predicted_sentiment': sentiment,
                'confidence': confidence,
                'probabilities': prob_dict
            }
            
        except Exception as e:
            return {"error": f"Prediction failed: {str(e)}"}

def main():
    """Main training pipeline"""
    print("🚀 Starting Intermediate Model Training Pipeline")
    print("=" * 50)
    
    # Initialize trainer
    trainer = IntermediateModelTrainer()
    
    # Load data
    df = trainer.load_data("../data/raw/social_media_data.csv")
    
    if df.empty:
        print("No data found. Please run data generator first.")
        return
    
    # Create features
    X, y = trainer.create_features(df)
    
    # Train model
    accuracy, precision, recall, f1 = trainer.train_model(X, y)
    
    # Save model
    trainer.save_model("../models/intermediate_model.pkl")
    
    # Test prediction
    print("\n🧪 Testing Predictions:")
    test_texts = [
        "I love this product! It's amazing! 😊",
        "This is terrible! I hate it! 😡",
        "It's okay, nothing special. 😐",
        "Best purchase ever! Highly recommend! 🎉",
        "Worst experience! So disappointed! 😞"
    ]
    
    for text in test_texts:
        result = trainer.predict_sentiment(text)
        if 'error' not in result:
            print(f"Text: {text}")
            print(f"Predicted: {result['predicted_sentiment']} (Confidence: {result['confidence']:.3f})")
            print()
    
    print("✅ Training completed successfully!")
    print(f"Final Model Performance:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")

if __name__ == "__main__":
    main()
