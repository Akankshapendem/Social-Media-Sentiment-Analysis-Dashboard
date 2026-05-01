"""
Simplified Data Generator for Intermediate Version
Creates realistic social media data for sentiment analysis training
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import re
from typing import List, Dict

class IntermediateDataGenerator:
    """
    Simplified but effective data generator for intermediate sentiment analysis
    """
    
    def __init__(self, num_samples: int = 5000):
        self.num_samples = num_samples
        
        # Simplified but effective templates
        self.positive_templates = [
            "I love {product}! {feature} is amazing! {emoji}",
            "{product} is great! {feature} works perfectly! {emoji}",
            "Amazing {product}! {feature} is fantastic! {emoji}",
            "Best {product} ever! {feature} is outstanding! {emoji}",
            "Excellent {product}! {feature} exceeded expectations! {emoji}"
        ]
        
        self.negative_templates = [
            "Terrible {product}! {feature} is broken! {emoji}",
            "{product} is awful! {feature} doesn't work! {emoji}",
            "Worst {product}! {feature} is useless! {emoji}",
            "Hate {product}! {feature} is frustrating! {emoji}",
            "Poor {product}! {feature} is disappointing! {emoji}"
        ]
        
        self.neutral_templates = [
            "{product} is okay. {feature} works as expected. {emoji}",
            "{product} is decent. {feature} is average. {emoji}",
            "{product} is fine. {feature} is acceptable. {emoji}",
            "{product} is standard. {feature} is normal. {emoji}",
            "{product} is adequate. {feature} is functional. {emoji}"
        ]
        
        # Product and feature lists
        self.products = [
            "iPhone", "Samsung", "MacBook", "Dell", "AirPods", "Sony",
            "iPad", "Surface", "Tesla", "Toyota", "Nike", "Adidas",
            "Netflix", "Spotify", "Amazon", "ChatGPT", "Zoom"
        ]
        
        self.features = [
            "battery", "camera", "screen", "performance", "design",
            "price", "quality", "service", "speed", "features", "interface"
        ]
        
        self.positive_emojis = ["😊", "👍", "❤️", "🎉", "🔥", "⭐", "🚀"]
        self.negative_emojis = ["😞", "👎", "💔", "😡", "🤬", "⚠️", "😤"]
        self.neutral_emojis = ["😐", "🤔", "📱", "💻", "🚗", "👟", "📺"]
        
        self.platforms = ["Twitter", "Instagram", "Facebook", "LinkedIn", "Reddit"]
    
    def generate_post(self, sentiment: str) -> Dict:
        """Generate a single social media post"""
        
        if sentiment == "positive":
            template = random.choice(self.positive_templates)
            emoji = random.choice(self.positive_emojis)
            likes = random.randint(10, 1000)
            shares = random.randint(5, 100)
            comments = random.randint(2, 50)
        elif sentiment == "negative":
            template = random.choice(self.negative_templates)
            emoji = random.choice(self.negative_emojis)
            likes = random.randint(0, 50)
            shares = random.randint(0, 20)
            comments = random.randint(0, 15)
        else:  # neutral
            template = random.choice(self.neutral_templates)
            emoji = random.choice(self.neutral_emojis)
            likes = random.randint(1, 100)
            shares = random.randint(0, 25)
            comments = random.randint(0, 10)
        
        product = random.choice(self.products)
        feature = random.choice(self.features)
        
        # Generate the post text
        text = template.format(product=product, feature=feature, emoji=emoji)
        
        # Add hashtags randomly
        if random.random() < 0.3:
            text += f" #{product.lower()}"
        if random.random() < 0.2:
            text += " #review"
        
        # Generate metadata
        username = f"user{random.randint(1000, 9999)}"
        platform = random.choice(self.platforms)
        timestamp = self._generate_timestamp()
        
        return {
            "id": f"post_{random.randint(100000, 999999)}",
            "text": text,
            "username": username,
            "platform": platform,
            "timestamp": timestamp,
            "likes": likes,
            "shares": shares,
            "comments": comments,
            "sentiment_label": sentiment
        }
    
    def _generate_timestamp(self) -> str:
        """Generate realistic timestamp"""
        days_ago = random.randint(0, 30)
        hours_ago = random.randint(0, 23)
        minutes_ago = random.randint(0, 59)
        
        timestamp = datetime.now() - timedelta(
            days=days_ago, hours=hours_ago, minutes=minutes_ago
        )
        return timestamp.strftime("%Y-%m-%d %H:%M:%S")
    
    def generate_dataset(self) -> pd.DataFrame:
        """Generate balanced dataset"""
        print(f"Generating {self.num_samples} social media posts...")
        
        # Create balanced dataset
        positive_samples = self.num_samples // 3
        negative_samples = self.num_samples // 3
        neutral_samples = self.num_samples - positive_samples - negative_samples
        
        data = []
        
        # Generate posts for each sentiment
        for _ in range(positive_samples):
            data.append(self.generate_post("positive"))
        
        for _ in range(negative_samples):
            data.append(self.generate_post("negative"))
        
        for _ in range(neutral_samples):
            data.append(self.generate_post("neutral"))
        
        # Shuffle the dataset
        random.shuffle(data)
        
        df = pd.DataFrame(data)
        
        print(f"Dataset generated successfully!")
        print(f"Positive: {len(df[df['sentiment_label'] == 'positive'])}")
        print(f"Negative: {len(df[df['sentiment_label'] == 'negative'])}")
        print(f"Neutral: {len(df[df['sentiment_label'] == 'neutral'])}")
        
        return df
    
    def save_dataset(self, df: pd.DataFrame, filename: str = "social_media_data.csv"):
        """Save dataset to CSV"""
        df.to_csv(filename, index=False)
        print(f"Dataset saved to {filename}")
        print(f"Shape: {df.shape}")

def main():
    """Main function to generate data"""
    generator = IntermediateDataGenerator(num_samples=5000)
    df = generator.generate_dataset()
    
    print("\nSample data:")
    print(df[['text', 'sentiment_label']].head())
    
    # Save datasets
    generator.save_dataset(df, "data/raw/social_media_data.csv")
    
    # Save smaller sample for testing
    sample_df = df.head(500)
    sample_df.to_csv("data/raw/social_media_sample.csv", index=False)
    print("Sample dataset saved to social_media_sample.csv")

if __name__ == "__main__":
    main()
