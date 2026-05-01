"""
Data Preprocessing Pipeline for Social Media Sentiment Analysis
Handles text cleaning, normalization, and preparation for ML models
"""

import pandas as pd
import numpy as np
import re
import string
from typing import List, Dict, Tuple, Optional
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from textblob import TextBlob
import warnings
warnings.filterwarnings('ignore')

# Download necessary NLTK data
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

class TextPreprocessor:
    """
    Comprehensive text preprocessing class for social media sentiment analysis
    """
    
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
        # Add social media specific stop words
        social_media_stopwords = {
            'rt', 'retweet', 'via', 'amp', 'gt', 'lt', 'quot', 'http', 'https',
            'www', 'com', 'org', 'net', 'edu', 'gov', 'co', 'io', 'ai',
            'like', 'follow', 'share', 'comment', 'post', 'tweet', 'instagram',
            'facebook', 'twitter', 'linkedin', 'tiktok', 'reddit', 'youtube'
        }
        self.stop_words.update(social_media_stopwords)
        
        # Contractions dictionary for expansion
        self.contractions = {
            "won't": "will not", "won't've": "will not have", "can't": "cannot",
            "can't've": "cannot have", "n't": " not", "'re": " are", "'s": " is",
            "'d": " would", "'ll": " will", "'t": " not", "'ve": " have", "'m": " am"
        }
        
    def clean_text(self, text: str) -> str:
        """
        Basic text cleaning for social media posts
        """
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove user mentions and hashtags symbols (keep the text)
        text = re.sub(r'@\w+|#', '', text)
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def expand_contractions(self, text: str) -> str:
        """Expand common English contractions"""
        for contraction, expansion in self.contractions.items():
            text = text.replace(contraction, expansion)
        return text
    
    def remove_punctuation(self, text: str) -> str:
        """Remove punctuation but keep important emoticons"""
        # Keep common emoticons
        emoticons = {
            ':)', ':(', ':D', ':P', ':-)', ':-(', ':-D', ':-P',
            '😊', '😢', '😍', '😡', '👍', '👎', '❤️', '💔', '🔥', '💯'
        }
        
        # Temporarily replace emoticons
        temp_emoticons = {}
        for i, emoticon in enumerate(emoticons):
            placeholder = f"EMOTICON_{i}"
            temp_emoticons[placeholder] = emoticon
            text = text.replace(emoticon, placeholder)
        
        # Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        # Restore emoticons
        for placeholder, emoticon in temp_emoticons.items():
            text = text.replace(placeholder, emoticon)
        
        return text
    
    def remove_numbers(self, text: str) -> str:
        """Remove numbers from text"""
        return re.sub(r'\d+', '', text)
    
    def tokenize_text(self, text: str) -> List[str]:
        """Tokenize text into words"""
        try:
            tokens = word_tokenize(text)
            return tokens
        except:
            # Fallback to simple split if tokenization fails
            return text.split()
    
    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """Remove stop words from tokens"""
        return [token for token in tokens if token not in self.stop_words and len(token) > 1]
    
    def lemmatize_tokens(self, tokens: List[str]) -> List[str]:
        """Lemmatize tokens to their base form"""
        return [self.lemmatizer.lemmatize(token) for token in tokens]
    
    def preprocess_text(self, text: str, 
                       remove_stopwords: bool = True,
                       lemmatize: bool = True) -> str:
        """
        Complete preprocessing pipeline for a single text
        """
        # Basic cleaning
        text = self.clean_text(text)
        
        # Expand contractions
        text = self.expand_contractions(text)
        
        # Remove numbers
        text = self.remove_numbers(text)
        
        # Remove punctuation
        text = self.remove_punctuation(text)
        
        # Tokenize
        tokens = self.tokenize_text(text)
        
        # Remove stopwords
        if remove_stopwords:
            tokens = self.remove_stopwords(tokens)
        
        # Lemmatize
        if lemmatize:
            tokens = self.lemmatize_tokens(tokens)
        
        # Join back to string
        processed_text = ' '.join(tokens)
        
        return processed_text
    
    def extract_features(self, text: str) -> Dict:
        """Extract additional features from text"""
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
            "\U0001F600-\U0001F64F"  # emoticons
            "\U0001F300-\U0001F5FF"  # symbols & pictographs
            "\U0001F680-\U0001F6FF"  # transport & map symbols
            "\U0001F1E0-\U0001F1FF"  # flags (iOS)
            "\U00002702-\U000027B0"
            "\U000024C2-\U0001F251"
            "]+"
        )
        features['emoji_count'] = len(emoji_pattern.findall(text))
        
        # Sentiment polarity using TextBlob (as additional feature)
        try:
            blob = TextBlob(text)
            features['textblob_polarity'] = blob.sentiment.polarity
            features['textblob_subjectivity'] = blob.sentiment.subjectivity
        except:
            features['textblob_polarity'] = 0
            features['textblob_subjectivity'] = 0
        
        return features

class DataPreprocessor:
    """
    Main data preprocessing class that handles the entire preprocessing pipeline
    """
    
    def __init__(self):
        self.text_processor = TextPreprocessor()
        
    def load_data(self, filepath: str) -> pd.DataFrame:
        """Load data from CSV file"""
        try:
            df = pd.read_csv(filepath)
            print(f"Data loaded successfully. Shape: {df.shape}")
            return df
        except Exception as e:
            print(f"Error loading data: {e}")
            return pd.DataFrame()
    
    def preprocess_dataframe(self, df: pd.DataFrame, 
                           text_column: str = 'text') -> pd.DataFrame:
        """
        Preprocess entire dataframe
        """
        print("Starting data preprocessing...")
        
        # Make a copy to avoid modifying original
        df_processed = df.copy()
        
        # Handle missing values
        df_processed[text_column] = df_processed[text_column].fillna('')
        
        # Apply text preprocessing
        print("Cleaning and preprocessing text...")
        df_processed['processed_text'] = df_processed[text_column].apply(
            lambda x: self.text_processor.preprocess_text(x)
        )
        
        # Extract additional features
        print("Extracting additional features...")
        features_list = []
        for text in df_processed[text_column]:
            features = self.text_processor.extract_features(text)
            features_list.append(features)
        
        features_df = pd.DataFrame(features_list)
        
        # Combine with original data
        df_processed = pd.concat([df_processed, features_df], axis=1)
        
        # Remove empty processed texts
        df_processed = df_processed[df_processed['processed_text'].str.len() > 0]
        
        print(f"Preprocessing completed. Final shape: {df_processed.shape}")
        
        return df_processed
    
    def save_processed_data(self, df: pd.DataFrame, filepath: str):
        """Save processed data to CSV"""
        df.to_csv(filepath, index=False)
        print(f"Processed data saved to {filepath}")
    
    def get_data_summary(self, df: pd.DataFrame) -> Dict:
        """Get summary statistics of the processed data"""
        summary = {
            'total_samples': len(df),
            'columns': list(df.columns),
            'sentiment_distribution': df['sentiment_label'].value_counts().to_dict() if 'sentiment_label' in df.columns else None,
            'avg_text_length': df['processed_text'].str.len().mean(),
            'avg_word_count': df['processed_text'].str.split().str.len().mean(),
            'missing_values': df.isnull().sum().to_dict()
        }
        
        return summary

def main():
    """Main function to run preprocessing pipeline"""
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor()
    
    # Load raw data
    print("Loading raw data...")
    df = preprocessor.load_data("../data/raw/social_media_data.csv")
    
    if df.empty:
        print("No data found. Please run data_generator.py first.")
        return
    
    # Display basic info
    print("\nOriginal data info:")
    print(df.info())
    print("\nSample of original data:")
    print(df[['text', 'sentiment_label']].head())
    
    # Preprocess data
    df_processed = preprocessor.preprocess_dataframe(df, text_column='text')
    
    # Display processed info
    print("\nProcessed data info:")
    print(df_processed.info())
    print("\nSample of processed data:")
    print(df_processed[['text', 'processed_text', 'sentiment_label']].head())
    
    # Get summary
    summary = preprocessor.get_data_summary(df_processed)
    print("\nData Summary:")
    for key, value in summary.items():
        print(f"{key}: {value}")
    
    # Save processed data
    preprocessor.save_processed_data(df_processed, "../data/processed/processed_social_media_data.csv")
    
    # Save a smaller sample for quick testing
    sample_df = df_processed.head(1000)
    sample_df.to_csv("../data/processed/processed_sample.csv", index=False)
    print("Sample processed data saved to processed_sample.csv")

if __name__ == "__main__":
    main()
