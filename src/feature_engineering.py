"""
Feature Engineering for Social Media Sentiment Analysis
Creates advanced features and prepares data for ML models
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import pickle
import re
from typing import Dict, List, Tuple, Optional
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

class FeatureEngineer:
    """
    Advanced feature engineering for sentiment analysis
    """
    
    def __init__(self):
        self.tfidf_vectorizer = None
        self.count_vectorizer = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
        # Sentiment word lists (can be expanded)
        self.positive_words = {
            'good', 'great', 'excellent', 'amazing', 'awesome', 'fantastic',
            'wonderful', 'perfect', 'love', 'best', 'brilliant', 'outstanding',
            'superb', 'marvelous', 'terrific', 'delightful', 'impressive',
            'remarkable', 'exceptional', 'phenomenal', 'stellar', 'spectacular'
        }
        
        self.negative_words = {
            'bad', 'terrible', 'awful', 'horrible', 'worst', 'hate', 'disgusting',
            'disappointing', 'frustrating', 'annoying', 'useless', 'waste',
            'pathetic', 'disaster', 'failure', 'broken', 'poor', 'unacceptable',
            'inadequate', 'substandard', 'mediocre', 'unsatisfactory', 'dreadful'
        }
        
        self.negation_words = {
            'not', 'no', 'never', 'none', 'nothing', 'neither', 'nowhere',
            'nobody', 'cannot', "can't", "won't", "don't", "didn't", "doesn't",
            "isn't", "aren't", "wasn't", "weren't", "shouldn't", "couldn't",
            "wouldn't", "mustn't", "mightn't", "needn't"
        }
        
    def create_text_features(self, df: pd.DataFrame, text_column: str = 'processed_text') -> pd.DataFrame:
        """
        Create advanced text-based features
        """
        df_features = df.copy()
        
        # Sentiment word counts
        df_features['positive_word_count'] = df_features[text_column].apply(
            lambda x: len([word for word in str(x).split() if word in self.positive_words])
        )
        
        df_features['negative_word_count'] = df_features[text_column].apply(
            lambda x: len([word for word in str(x).split() if word in self.negative_words])
        )
        
        # Negation count
        df_features['negation_count'] = df_features[text_column].apply(
            lambda x: len([word for word in str(x).split() if word in self.negation_words])
        )
        
        # Sentiment ratio
        df_features['sentiment_ratio'] = (
            df_features['positive_word_count'] - df_features['negative_word_count']
        ) / (df_features['positive_word_count'] + df_features['negative_word_count'] + 1)
        
        # Text complexity features
        df_features['unique_word_count'] = df_features[text_column].apply(
            lambda x: len(set(str(x).split()))
        )
        
        df_features['lexical_diversity'] = (
            df_features['unique_word_count'] / (df_features['word_count'] + 1)
        )
        
        # Readability approximation (average word length and sentence complexity)
        df_features['avg_word_length'] = df_features[text_column].apply(
            lambda x: np.mean([len(word) for word in str(x).split()]) if str(x).split() else 0
        )
        
        # Punctuation features
        df_features['punctuation_ratio'] = (
            df_features['exclamation_count'] + df_features['question_count']
        ) / (df_features['char_count'] + 1)
        
        # Capitalization ratio
        df_features['capitalization_ratio'] = (
            df_features['uppercase_count'] / (df_features['char_count'] + 1)
        )
        
        return df_features
    
    def create_vectorized_features(self, df: pd.DataFrame, 
                                  text_column: str = 'processed_text',
                                  max_features: int = 5000,
                                  ngram_range: Tuple = (1, 2)) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create TF-IDF and Count vectorized features
        """
        texts = df[text_column].fillna('').astype(str)
        
        # TF-IDF Vectorization
        if self.tfidf_vectorizer is None:
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=max_features,
                ngram_range=ngram_range,
                stop_words='english',
                min_df=2,
                max_df=0.95
            )
            tfidf_features = self.tfidf_vectorizer.fit_transform(texts)
        else:
            tfidf_features = self.tfidf_vectorizer.transform(texts)
        
        # Count Vectorization (for additional features)
        if self.count_vectorizer is None:
            self.count_vectorizer = CountVectorizer(
                max_features=max_features//2,
                ngram_range=(1, 1),
                stop_words='english',
                min_df=2,
                max_df=0.95
            )
            count_features = self.count_vectorizer.fit_transform(texts)
        else:
            count_features = self.count_vectorizer.transform(texts)
        
        return tfidf_features.toarray(), count_features.toarray()
    
    def create_sentiment_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create sentiment-specific features
        """
        df_sentiment = df.copy()
        
        # VADER-like sentiment features (simplified)
        def calculate_sentiment_score(text):
            text = str(text).lower()
            words = text.split()
            
            positive_score = sum(1 for word in words if word in self.positive_words)
            negative_score = sum(1 for word in words if word in self.negative_words)
            
            # Handle negation
            negated_positive = 0
            negated_negative = 0
            
            for i, word in enumerate(words):
                if word in self.negation_words and i < len(words) - 1:
                    next_word = words[i + 1]
                    if next_word in self.positive_words:
                        negated_positive += 1
                    elif next_word in self.negative_words:
                        negated_negative += 1
            
            # Adjust scores
            positive_score -= negated_positive
            negative_score -= negated_negative
            
            total = positive_score + negative_score
            if total == 0:
                return 0
            
            return (positive_score - negative_score) / (positive_score + negative_score + 1)
        
        df_sentiment['calculated_sentiment'] = df_sentiment['processed_text'].apply(calculate_sentiment_score)
        
        # Emotion indicators
        df_sentiment['has_positive_emotion'] = (
            df_sentiment['positive_word_count'] > 0
        ).astype(int)
        
        df_sentiment['has_negative_emotion'] = (
            df_sentiment['negative_word_count'] > 0
        ).astype(int)
        
        df_sentiment['has_mixed_emotion'] = (
            (df_sentiment['positive_word_count'] > 0) & 
            (df_sentiment['negative_word_count'] > 0)
        ).astype(int)
        
        return df_sentiment
    
    def create_platform_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create platform-specific features
        """
        df_platform = df.copy()
        
        # Platform encoding
        platform_dummies = pd.get_dummies(df_platform['platform'], prefix='platform')
        df_platform = pd.concat([df_platform, platform_dummies], axis=1)
        
        # Engagement features
        df_platform['engagement_score'] = (
            df_platform['likes'] * 0.5 + 
            df_platform['shares'] * 1.0 + 
            df_platform['comments'] * 0.3
        )
        
        # Log transform engagement features (to handle skewness)
        df_platform['log_likes'] = np.log1p(df_platform['likes'])
        df_platform['log_shares'] = np.log1p(df_platform['shares'])
        df_platform['log_comments'] = np.log1p(df_platform['comments'])
        df_platform['log_engagement'] = np.log1p(df_platform['engagement_score'])
        
        return df_platform
    
    def prepare_features(self, df: pd.DataFrame, 
                        text_column: str = 'processed_text',
                        include_vectorized: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare all features for machine learning
        """
        print("Creating text features...")
        df_features = self.create_text_features(df, text_column)
        
        print("Creating sentiment features...")
        df_features = self.create_sentiment_features(df_features)
        
        print("Creating platform features...")
        df_features = self.create_platform_features(df_features)
        
        # Select numerical features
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
        
        # Add platform dummies if they exist
        platform_cols = [col for col in df_features.columns if col.startswith('platform_')]
        numerical_features.extend(platform_cols)
        
        # Get numerical features matrix
        X_numerical = df_features[numerical_features].fillna(0).values
        
        # Scale numerical features
        X_numerical_scaled = self.scaler.fit_transform(X_numerical)
        
        if include_vectorized:
            print("Creating vectorized features...")
            tfidf_features, count_features = self.create_vectorized_features(df_features, text_column)
            
            # Combine all features
            X_combined = np.hstack([X_numerical_scaled, tfidf_features, count_features])
        else:
            X_combined = X_numerical_scaled
        
        return X_combined, df_features
    
    def prepare_labels(self, df: pd.DataFrame, label_column: str = 'sentiment_label') -> np.ndarray:
        """
        Prepare labels for machine learning
        """
        labels = df[label_column].values
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(labels)
        
        return y_encoded
    
    def split_data(self, X: np.ndarray, y: np.ndarray, 
                   test_size: float = 0.2, 
                   random_state: int = 42) -> Tuple:
        """
        Split data into train and test sets
        """
        return train_test_split(X, y, test_size=test_size, 
                               random_state=random_state, stratify=y)
    
    def save_vectorizers(self, filepath_prefix: str):
        """
        Save fitted vectorizers and scalers
        """
        with open(f"{filepath_prefix}_tfidf.pkl", 'wb') as f:
            pickle.dump(self.tfidf_vectorizer, f)
        
        with open(f"{filepath_prefix}_count.pkl", 'wb') as f:
            pickle.dump(self.count_vectorizer, f)
        
        with open(f"{filepath_prefix}_scaler.pkl", 'wb') as f:
            pickle.dump(self.scaler, f)
        
        with open(f"{filepath_prefix}_label_encoder.pkl", 'wb') as f:
            pickle.dump(self.label_encoder, f)
        
        print(f"Vectorizers and scalers saved with prefix: {filepath_prefix}")
    
    def load_vectorizers(self, filepath_prefix: str):
        """
        Load fitted vectorizers and scalers
        """
        with open(f"{filepath_prefix}_tfidf.pkl", 'rb') as f:
            self.tfidf_vectorizer = pickle.load(f)
        
        with open(f"{filepath_prefix}_count.pkl", 'rb') as f:
            self.count_vectorizer = pickle.load(f)
        
        with open(f"{filepath_prefix}_scaler.pkl", 'rb') as f:
            self.scaler = pickle.load(f)
        
        with open(f"{filepath_prefix}_label_encoder.pkl", 'rb') as f:
            self.label_encoder = pickle.load(f)
        
        print(f"Vectorizers and scalers loaded from prefix: {filepath_prefix}")

def main():
    """Main function to run feature engineering pipeline"""
    
    # Initialize feature engineer
    feature_engineer = FeatureEngineer()
    
    # Load processed data
    print("Loading processed data...")
    try:
        df = pd.read_csv("../data/processed/processed_social_media_data.csv")
        print(f"Data loaded successfully. Shape: {df.shape}")
    except FileNotFoundError:
        print("Processed data not found. Please run preprocessing.py first.")
        return
    
    # Prepare features
    print("Preparing features...")
    X, df_features = feature_engineer.prepare_features(df)
    
    # Prepare labels
    print("Preparing labels...")
    y = feature_engineer.prepare_labels(df_features)
    
    print(f"Features shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    print(f"Label classes: {feature_engineer.label_encoder.classes_}")
    
    # Split data
    X_train, X_test, y_train, y_test = feature_engineer.split_data(X, y)
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    
    # Save vectorizers
    feature_engineer.save_vectorizers("../models/feature_engineering")
    
    # Save feature data
    df_features.to_csv("../data/processed/features_engineered_data.csv", index=False)
    
    # Save train/test splits
    np.save("../data/processed/X_train.npy", X_train)
    np.save("../data/processed/X_test.npy", X_test)
    np.save("../data/processed/y_train.npy", y_train)
    np.save("../data/processed/y_test.npy", y_test)
    
    print("Feature engineering completed successfully!")
    print("Files saved:")
    print("- features_engineered_data.csv")
    print("- X_train.npy, X_test.npy")
    print("- y_train.npy, y_test.npy")
    print("- feature_engineering_*.pkl (vectorizers and scalers)")

if __name__ == "__main__":
    main()
