"""
Synthetic Social Media Data Generator
Creates realistic social media posts for sentiment analysis training
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import re
from typing import List, Dict, Tuple

class SocialMediaDataGenerator:
    """
    Generates synthetic social media data with realistic patterns
    for sentiment analysis model training
    """
    
    def __init__(self, num_samples: int = 10000):
        self.num_samples = num_samples
        
        # Templates for different sentiment categories
        self.positive_templates = [
            "I absolutely love {product}! {feature} is amazing! {emoji}",
            "{product} is the best! {feature} works perfectly! {emoji}",
            "Just tried {product} and I'm impressed! {feature} is fantastic! {emoji}",
            "{product} exceeded my expectations! {feature} is incredible! {emoji}",
            "Amazing experience with {product}! {feature} is outstanding! {emoji}",
            "{product} is a game changer! {feature} is brilliant! {emoji}",
            "Highly recommend {product}! {feature} is exceptional! {emoji}",
            "{product} is worth every penny! {feature} is superb! {emoji}",
            "Can't stop using {product}! {feature} is revolutionary! {emoji}",
            "{product} is simply perfect! {feature} is mind-blowing! {emoji}"
        ]
        
        self.negative_templates = [
            "Terrible experience with {product}! {feature} is broken! {emoji}",
            "{product} is a waste of money! {feature} doesn't work! {emoji}",
            "Very disappointed with {product}! {feature} is awful! {emoji}",
            "{product} failed to deliver! {feature} is useless! {emoji}",
            "Avoid {product} at all costs! {feature} is terrible! {emoji}",
            "{product} is a complete disaster! {feature} is frustrating! {emoji}",
            "Regret buying {product}! {feature} is poorly designed! {emoji}",
            "{product} is overrated! {feature} is disappointing! {emoji}",
            "{product} is not worth it! {feature} is a joke! {emoji}",
            "Worst purchase ever! {product} and {feature} are terrible! {emoji}"
        ]
        
        self.neutral_templates = [
            "Just received {product}. {feature} seems okay. {emoji}",
            "Tried {product} today. {feature} works as expected. {emoji}",
            "{product} is decent. {feature} is average. {emoji}",
            "Using {product} for a week now. {feature} is fine. {emoji}",
            "{product} arrived on time. {feature} is functional. {emoji}",
            "First impression of {product}: {feature} is standard. {emoji}",
            "{product} meets basic requirements. {feature} is adequate. {emoji}",
            "Testing {product} currently. {feature} is acceptable. {emoji}",
            "{product} is what I expected. {feature} is normal. {emoji}",
            "Average experience with {product}. {feature} is typical. {emoji}"
        ]
        
        # Product and feature lists
        self.products = [
            "iPhone 15", "Samsung Galaxy S24", "MacBook Pro", "Dell XPS",
            "AirPods Pro", "Sony WH-1000XM5", "iPad Pro", "Microsoft Surface",
            "Tesla Model 3", "Toyota Camry", "Nike Air Max", "Adidas Ultraboost",
            "Netflix", "Spotify", "Amazon Prime", "Disney+",
            "ChatGPT", "GitHub Copilot", "Zoom", "Slack"
        ]
        
        self.features = [
            "the battery life", "the camera quality", "the user interface",
            "the performance", "the design", "the customer service",
            "the price", "the durability", "the features", "the compatibility",
            "the speed", "the accuracy", "the reliability", "the ease of use",
            "the sound quality", "the display", "the software", "the hardware"
        ]
        
        # Positive and negative emojis
        self.positive_emojis = ["😊", "👍", "❤️", "🎉", "🔥", "💯", "⭐", "🚀", "💪", "👏"]
        self.negative_emojis = ["😞", "👎", "💔", "😡", "🤬", "💩", "⚠️", "🚫", "😤", "🙄"]
        self.neutral_emojis = ["😐", "🤔", "📱", "💻", "🚗", "👟", "🎧", "📺", "⏰", "📊"]
        
        # Social media platforms
        self.platforms = ["Twitter", "Instagram", "Facebook", "LinkedIn", "Reddit", "TikTok"]
        
    def generate_post(self, sentiment: str) -> Dict:
        """Generate a single social media post with specified sentiment"""
        
        if sentiment == "positive":
            template = random.choice(self.positive_templates)
            emoji = random.choice(self.positive_emojis)
            sentiment_score = random.uniform(0.6, 1.0)
        elif sentiment == "negative":
            template = random.choice(self.negative_templates)
            emoji = random.choice(self.negative_emojis)
            sentiment_score = random.uniform(-1.0, -0.6)
        else:  # neutral
            template = random.choice(self.neutral_templates)
            emoji = random.choice(self.neutral_emojis)
            sentiment_score = random.uniform(-0.3, 0.3)
        
        product = random.choice(self.products)
        feature = random.choice(self.features)
        
        # Generate the post text
        text = template.format(product=product, feature=feature, emoji=emoji)
        
        # Add some realistic variations
        if random.random() < 0.3:
            text = text + " #" + product.replace(" ", "").replace("+", "")
        if random.random() < 0.2:
            text = text + " #" + random.choice(["review", "tech", "product", "experience", "feedback"])
        
        # Generate metadata
        username = self._generate_username()
        platform = random.choice(self.platforms)
        timestamp = self._generate_timestamp()
        likes = random.randint(0, 1000) if sentiment == "positive" else random.randint(0, 500)
        shares = random.randint(0, 100) if sentiment == "positive" else random.randint(0, 50)
        comments = random.randint(0, 200) if sentiment != "neutral" else random.randint(0, 50)
        
        return {
            "id": f"post_{random.randint(100000, 999999)}",
            "text": text,
            "username": username,
            "platform": platform,
            "timestamp": timestamp,
            "likes": likes,
            "shares": shares,
            "comments": comments,
            "sentiment_label": sentiment,
            "sentiment_score": round(sentiment_score, 3),
            "product_mentioned": product,
            "feature_mentioned": feature
        }
    
    def _generate_username(self) -> str:
        """Generate realistic usernames"""
        prefixes = ["user", "tech", "review", "customer", "fan", "critic", "analyst", "expert"]
        suffixes = ["123", "456", "789", "2024", "pro", "max", "x", "plus"]
        numbers = random.randint(1, 9999)
        
        return f"{random.choice(prefixes)}{numbers}{random.choice(suffixes)}"
    
    def _generate_timestamp(self) -> str:
        """Generate realistic timestamps within the last 30 days"""
        days_ago = random.randint(0, 30)
        hours_ago = random.randint(0, 23)
        minutes_ago = random.randint(0, 59)
        
        timestamp = datetime.now() - timedelta(days=days_ago, hours=hours_ago, minutes=minutes_ago)
        return timestamp.strftime("%Y-%m-%d %H:%M:%S")
    
    def generate_dataset(self) -> pd.DataFrame:
        """Generate complete dataset with balanced sentiment distribution"""
        
        print(f"Generating {self.num_samples} synthetic social media posts...")
        
        # Create balanced dataset
        positive_samples = self.num_samples // 3
        negative_samples = self.num_samples // 3
        neutral_samples = self.num_samples - positive_samples - negative_samples
        
        data = []
        
        # Generate positive posts
        for _ in range(positive_samples):
            data.append(self.generate_post("positive"))
        
        # Generate negative posts
        for _ in range(negative_samples):
            data.append(self.generate_post("negative"))
        
        # Generate neutral posts
        for _ in range(neutral_samples):
            data.append(self.generate_post("neutral"))
        
        # Shuffle the dataset
        random.shuffle(data)
        
        df = pd.DataFrame(data)
        
        print(f"Dataset generated successfully!")
        print(f"Positive posts: {len(df[df['sentiment_label'] == 'positive'])}")
        print(f"Negative posts: {len(df[df['sentiment_label'] == 'negative'])}")
        print(f"Neutral posts: {len(df[df['sentiment_label'] == 'neutral'])}")
        
        return df
    
    def save_dataset(self, df: pd.DataFrame, filename: str = "social_media_data.csv"):
        """Save dataset to CSV file"""
        df.to_csv(filename, index=False)
        print(f"Dataset saved to {filename}")
        print(f"Shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")

def main():
    """Main function to generate and save synthetic social media data"""
    
    # Initialize generator
    generator = SocialMediaDataGenerator(num_samples=10000)
    
    # Generate dataset
    df = generator.generate_dataset()
    
    # Display sample data
    print("\nSample data:")
    print(df.head())
    print("\nData types:")
    print(df.dtypes)
    print("\nSentiment distribution:")
    print(df['sentiment_label'].value_counts())
    
    # Save dataset
    generator.save_dataset(df, "../data/raw/social_media_data.csv")
    
    # Save a smaller sample for quick testing
    sample_df = df.head(1000)
    sample_df.to_csv("../data/raw/social_media_sample.csv", index=False)
    print("Sample dataset (1000 posts) saved to social_media_sample.csv")

if __name__ == "__main__":
    main()
