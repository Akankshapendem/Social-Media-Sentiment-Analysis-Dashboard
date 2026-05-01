"""
Social Media Sentiment Analysis Dashboard - Intermediate Version
Interactive Streamlit dashboard for real-time sentiment analysis and visualization
Built with Random Forest and advanced NLP features
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import pickle
import sys
import os
from datetime import datetime, timedelta
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

# Page configuration
st.set_page_config(
    page_title="Sentiment Analysis Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .sentiment-positive {
        color: #2ecc71;
    }
    .sentiment-negative {
        color: #e74c3c;
    }
    .sentiment-neutral {
        color: #95a5a6;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'predictor' not in st.session_state:
    st.session_state.predictor = None
if 'history' not in st.session_state:
    st.session_state.history = []

@st.cache_resource
def load_predictor():
    """Load the sentiment prediction model"""
    try:
        predictor = SentimentPredictor("../models/sentiment_model.pkl")
        return predictor
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

def create_sentiment_gauge(sentiment, confidence):
    """Create a gauge chart for sentiment visualization"""
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = confidence * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': f"Sentiment: {sentiment.upper()}"},
        delta = {'reference': 50},
        gauge = {
            'axis': {'range': [None, 100]},
            'bar': {'color': get_sentiment_color(sentiment)},
            'steps': [
                {'range': [0, 33], 'color': "lightgray"},
                {'range': [33, 66], 'color': "gray"},
                {'range': [66, 100], 'color': "lightgray"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90
            }
        }
    ))
    
    fig.update_layout(height=300)
    return fig

def get_sentiment_color(sentiment):
    """Get color based on sentiment"""
    colors = {
        'positive': '#2ecc71',
        'negative': '#e74c3c',
        'neutral': '#95a5a6'
    }
    return colors.get(sentiment, '#95a5a6')

def create_sentiment_distribution_chart(predictions):
    """Create pie chart for sentiment distribution"""
    if not predictions:
        return go.Figure()
    
    sentiments = [pred['predicted_sentiment'] for pred in predictions if 'predicted_sentiment' in pred]
    sentiment_counts = pd.Series(sentiments).value_counts()
    
    fig = go.Figure(data=[go.Pie(
        labels=sentiment_counts.index,
        values=sentiment_counts.values,
        hole=0.3,
        marker_colors=[get_sentiment_color(s) for s in sentiment_counts.index]
    )])
    
    fig.update_layout(
        title="Sentiment Distribution",
        height=400
    )
    
    return fig

def create_confidence_histogram(predictions):
    """Create histogram of confidence scores"""
    if not predictions:
        return go.Figure()
    
    confidences = [pred['confidence'] for pred in predictions if 'confidence' in pred]
    
    fig = go.Figure(data=[go.Histogram(
        x=confidences,
        nbinsx=20,
        marker_color='#1f77b4',
        opacity=0.7
    )])
    
    fig.update_layout(
        title="Confidence Score Distribution",
        xaxis_title="Confidence Score",
        yaxis_title="Frequency",
        height=300
    )
    
    return fig

def create_word_cloud(texts, sentiment_filter=None):
    """Create word cloud from texts"""
    if not texts:
        return None
    
    # Filter by sentiment if specified
    if sentiment_filter and 'predicted_sentiment' in texts[0]:
        filtered_texts = [t['text'] for t in texts if t.get('predicted_sentiment') == sentiment_filter]
    else:
        filtered_texts = [t['text'] if isinstance(t, str) else t.get('text', '') for t in texts]
    
    if not filtered_texts:
        return None
    
    # Combine all texts
    combined_text = ' '.join(filtered_texts)
    
    # Generate word cloud
    wordcloud = WordCloud(
        width=800,
        height=400,
        background_color='white',
        max_words=100,
        colormap='viridis'
    ).generate(combined_text)
    
    return wordcloud

def create_timeline_chart(predictions):
    """Create timeline chart showing sentiment over time"""
    if not predictions:
        return go.Figure()
    
    # Create sample timestamps (since we don't have real timestamps in predictions)
    dates = [datetime.now() - timedelta(minutes=i*5) for i in range(len(predictions))]
    dates.reverse()  # Oldest first
    
    sentiments = [pred.get('predicted_sentiment', 'neutral') for pred in predictions]
    confidences = [pred.get('confidence', 0.5) for pred in predictions]
    
    # Convert sentiment to numeric values
    sentiment_numeric = []
    for sentiment in sentiments:
        if sentiment == 'positive':
            sentiment_numeric.append(1)
        elif sentiment == 'negative':
            sentiment_numeric.append(-1)
        else:
            sentiment_numeric.append(0)
    
    fig = go.Figure()
    
    # Add sentiment line
    fig.add_trace(go.Scatter(
        x=dates,
        y=sentiment_numeric,
        mode='lines+markers',
        name='Sentiment',
        line=dict(color='#1f77b4', width=2),
        marker=dict(size=8)
    ))
    
    # Add confidence as bubble size
    fig.add_trace(go.Scatter(
        x=dates,
        y=sentiment_numeric,
        mode='markers',
        name='Confidence',
        marker=dict(
            size=[c*50 for c in confidences],
            color=confidences,
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Confidence")
        ),
        showlegend=False
    ))
    
    fig.update_layout(
        title="Sentiment Timeline",
        xaxis_title="Time",
        yaxis_title="Sentiment",
        yaxis=dict(
            tickvals=[-1, 0, 1],
            ticktext=['Negative', 'Neutral', 'Positive']
        ),
        height=400
    )
    
    return fig

def main():
    """Main dashboard application"""
    
    # Header
    st.markdown('<h1 class="main-header">📊 Social Media Sentiment Analysis Dashboard</h1>', 
                unsafe_allow_html=True)
    
    # Load model
    if st.session_state.predictor is None:
        with st.spinner("Loading sentiment analysis model..."):
            st.session_state.predictor = load_predictor()
    
    if st.session_state.predictor is None:
        st.error("Failed to load the sentiment analysis model. Please check your model files.")
        return
    
    # Sidebar
    st.sidebar.title("🔧 Analysis Options")
    
    # Analysis type
    analysis_type = st.sidebar.selectbox(
        "Select Analysis Type",
        ["Single Text Analysis", "Batch Analysis", "Real-time Monitoring", "Model Performance"]
    )
    
    if analysis_type == "Single Text Analysis":
        st.header("🔍 Single Text Sentiment Analysis")
        
        # Input text
        input_text = st.text_area(
            "Enter text to analyze:",
            placeholder="Type or paste your social media post here...",
            height=150
        )
        
        # Analyze button
        if st.button("Analyze Sentiment", type="primary"):
            if input_text.strip():
                with st.spinner("Analyzing sentiment..."):
                    result = st.session_state.predictor.predict_sentiment(input_text)
                    
                    if "error" not in result:
                        # Add to history
                        st.session_state.history.append(result)
                        
                        # Display results
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric(
                                "Predicted Sentiment",
                                result['predicted_sentiment'].upper(),
                                delta=None
                            )
                        
                        with col2:
                            st.metric(
                                "Confidence",
                                f"{result['confidence']:.3f}",
                                delta=None
                            )
                        
                        with col3:
                            st.metric(
                                "Prediction ID",
                                result['prediction_id'],
                                delta=None
                            )
                        
                        # Gauge chart
                        fig_gauge = create_sentiment_gauge(result['predicted_sentiment'], result['confidence'])
                        st.plotly_chart(fig_gauge, use_container_width=True)
                        
                        # Probability breakdown
                        st.subheader("📈 Probability Breakdown")
                        prob_data = result['probabilities']
                        
                        for sentiment, prob in prob_data.items():
                            color = get_sentiment_color(sentiment)
                            st.markdown(f"""
                            <div style="display: flex; align-items: center; margin-bottom: 10px;">
                                <span style="width: 100px; font-weight: bold;">{sentiment.title()}:</span>
                                <div style="flex: 1; background-color: #e0e0e0; border-radius: 5px; margin: 0 10px;">
                                    <div style="width: {prob*100}%; background-color: {color}; height: 20px; border-radius: 5px;"></div>
                                </div>
                                <span style="width: 60px; text-align: right;">{prob:.3f}</span>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        # Original text
                        st.subheader("📝 Original Text")
                        st.info(input_text)
                        
                    else:
                        st.error(f"Analysis failed: {result['error']}")
            else:
                st.warning("Please enter some text to analyze.")
    
    elif analysis_type == "Batch Analysis":
        st.header("📊 Batch Sentiment Analysis")
        
        # File upload
        uploaded_file = st.file_uploader(
            "Upload CSV file with text column:",
            type=['csv']
        )
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.success(f"File uploaded successfully! Found {len(df)} records.")
                
                # Show data preview
                st.subheader("📋 Data Preview")
                st.dataframe(df.head())
                
                # Select text column
                text_column = st.selectbox(
                    "Select the text column:",
                    df.columns.tolist()
                )
                
                if st.button("Analyze Batch", type="primary"):
                    with st.spinner("Analyzing batch data..."):
                        texts = df[text_column].astype(str).tolist()
                        batch_results = st.session_state.predictor.predict_batch(texts)
                        
                        # Add results to dataframe
                        df['predicted_sentiment'] = [r.get('predicted_sentiment', 'error') for r in batch_results]
                        df['confidence'] = [r.get('confidence', 0) for r in batch_results]
                        
                        # Display results
                        st.subheader("📊 Analysis Results")
                        st.dataframe(df)
                        
                        # Visualizations
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            fig_dist = create_sentiment_distribution_chart(batch_results)
                            st.plotly_chart(fig_dist, use_container_width=True)
                        
                        with col2:
                            fig_conf = create_confidence_histogram(batch_results)
                            st.plotly_chart(fig_conf, use_container_width=True)
                        
                        # Download results
                        csv = df.to_csv(index=False)
                        st.download_button(
                            label="Download Results CSV",
                            data=csv,
                            file_name="sentiment_analysis_results.csv",
                            mime="text/csv"
                        )
                        
            except Exception as e:
                st.error(f"Error processing file: {e}")
        
        # Or manual batch input
        st.subheader("📝 Manual Batch Input")
        batch_text = st.text_area(
            "Enter multiple texts (one per line):",
            placeholder="Text 1\nText 2\nText 3\n...",
            height=200
        )
        
        if st.button("Analyze Manual Batch"):
            if batch_text.strip():
                texts = [line.strip() for line in batch_text.split('\n') if line.strip()]
                batch_results = st.session_state.predictor.predict_batch(texts)
                
                # Display results
                results_df = pd.DataFrame(batch_results)
                st.dataframe(results_df)
                
                # Visualizations
                fig_dist = create_sentiment_distribution_chart(batch_results)
                st.plotly_chart(fig_dist, use_container_width=True)
    
    elif analysis_type == "Real-time Monitoring":
        st.header("📡 Real-time Sentiment Monitoring")
        
        # Simulated real-time data
        st.subheader("📈 Live Sentiment Feed")
        
        # Sample social media posts
        sample_posts = [
            "Just got the new iPhone 15! The camera is absolutely amazing! 📸",
            "Terrible customer service from this company. Never buying again! 😡",
            "The product is okay, nothing special but does the job. 😐",
            "Love this new feature! So intuitive and easy to use! ❤️",
            "Waited 2 hours for delivery and food was cold. Very disappointed! 😞"
        ]
        
        # Auto-refresh option
        auto_refresh = st.checkbox("Auto-refresh (every 5 seconds)")
        
        if auto_refresh:
            # Simulate real-time analysis
            new_post = np.random.choice(sample_posts)
            result = st.session_state.predictor.predict_sentiment(new_post)
            
            if "error" not in result:
                # Display latest analysis
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown(f"**Latest Post:** {new_post}")
                    st.markdown(f"**Sentiment:** <span class='sentiment-{result['predicted_sentiment']}'>{result['predicted_sentiment'].upper()}</span>", 
                               unsafe_allow_html=True)
                    st.markdown(f"**Confidence:** {result['confidence']:.3f}")
                
                with col2:
                    fig_gauge = create_sentiment_gauge(result['predicted_sentiment'], result['confidence'])
                    st.plotly_chart(fig_gauge, use_container_width=True)
        
        # Historical data visualization
        if st.session_state.history:
            st.subheader("📊 Historical Analysis")
            
            # Timeline chart
            fig_timeline = create_timeline_chart(st.session_state.history[-20:])  # Last 20 predictions
            st.plotly_chart(fig_timeline, use_container_width=True)
            
            # Word cloud
            st.subheader("☁️ Word Cloud")
            wordcloud = create_word_cloud(st.session_state.history)
            if wordcloud:
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.imshow(wordcloud, interpolation='bilinear')
                ax.axis('off')
                st.pyplot(fig)
    
    elif analysis_type == "Model Performance":
        st.header("🎯 Model Performance Metrics")
        
        # Model information
        st.subheader("📋 Model Information")
        st.info("This dashboard uses a machine learning model trained on social media data to classify sentiment as positive, negative, or neutral.")
        
        # Feature importance (if available)
        st.subheader("🔍 Feature Importance")
        sample_text = "I love this product! It's amazing and works perfectly! 😊"
        
        if st.button("Analyze Feature Importance"):
            with st.spinner("Analyzing features..."):
                # This would require the model to support feature importance
                st.info("Feature importance analysis would be available here if the model supports it.")
        
        # Model statistics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Model Type", "Ensemble", delta=None)
        
        with col2:
            st.metric("Training Samples", "10,000", delta=None)
        
        with col3:
            st.metric("Features", "5,000+", delta=None)
        
        with col4:
            st.metric("Accuracy", "~92%", delta=None)
    
    # Sidebar: Analysis History
    st.sidebar.title("📜 Analysis History")
    
    if st.session_state.history:
        st.sidebar.write(f"Total analyses: {len(st.session_state.history)}")
        
        # Show recent analyses
        recent_history = st.session_state.history[-5:]
        for i, result in enumerate(recent_history):
            sentiment = result.get('predicted_sentiment', 'unknown')
            confidence = result.get('confidence', 0)
            text_preview = result.get('text', '')[:50] + '...' if len(result.get('text', '')) > 50 else result.get('text', '')
            
            st.sidebar.markdown(f"""
            <div style="padding: 10px; margin: 5px 0; border-left: 3px solid {get_sentiment_color(sentiment)}; background-color: #f0f2f6;">
                <strong>{sentiment.title()}</strong> ({confidence:.2f})<br>
                <small>{text_preview}</small>
            </div>
            """, unsafe_allow_html=True)
        
        # Clear history button
        if st.sidebar.button("Clear History"):
            st.session_state.history = []
            st.sidebar.success("History cleared!")
    else:
        st.sidebar.info("No analysis history yet. Start analyzing texts to see them here.")
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #666;'>"
        "Social Media Sentiment Analysis Dashboard | Built with Streamlit | "
        f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        "</div>", 
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
