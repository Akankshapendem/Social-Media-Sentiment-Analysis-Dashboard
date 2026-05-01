# System Architecture

## Overview

The Social Media Sentiment Analysis Dashboard follows a modular, microservices-inspired architecture designed for scalability, maintainability, and extensibility. The system is built using Python and leverages modern ML/NLP libraries to deliver real-time sentiment analysis capabilities.

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Frontend Layer                              │
│  ┌─────────────────────────────────────────────────────────┐  │
│  │              Streamlit Dashboard                        │  │
│  │  ┌─────────────┐ ┌─────────────┐ ┌─────────────────┐  │  │
│  │  │ Single Text │ │ Batch       │ │ Real-time       │  │  │
│  │  │ Analysis    │ │ Analysis    │ │ Monitoring      │  │  │
│  │  └─────────────┘ └─────────────┘ └─────────────────┘  │  │
│  └─────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    API Layer                                  │
│  ┌─────────────────────────────────────────────────────────┐  │
│  │              Prediction Engine                          │  │
│  │  ┌─────────────┐ ┌─────────────┐ ┌─────────────────┐  │  │
│  │  │ Real-time   │ │ Batch       │ │ Feature         │  │  │
│  │  │ Prediction  │ │ Processing  │ │ Importance      │  │  │
│  │  └─────────────┘ └─────────────┘ └─────────────────┘  │  │
│  └─────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                   ML Model Layer                               │
│  ┌─────────────────────────────────────────────────────────┐  │
│  │              Trained Models                             │  │
│  │  ┌─────────────┐ ┌─────────────┐ ┌─────────────────┐  │  │
│  │  │ Ensemble    │ │ Feature     │ │ Model           │  │  │
│  │  │ Model       │ │ Vectorizers │ │ Artifacts       │  │  │
│  │  └─────────────┘ └─────────────┘ └─────────────────┘  │  │
│  └─────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Data Layer                                   │
│  ┌─────────────────────────────────────────────────────────┐  │
│  │              Data Storage                               │  │
│  │  ┌─────────────┐ ┌─────────────┐ ┌─────────────────┐  │  │
│  │  │ Raw Data    │ │ Processed   │ │ Feature         │  │  │
│  │  │ (CSV/JSON)  │ │ Data        │ │ Engineering     │  │  │
│  │  └─────────────┘ └─────────────┘ └─────────────────┘  │  │
│  └─────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

## Component Architecture

### 1. Data Layer

#### Raw Data Storage
- **Location**: `data/raw/`
- **Format**: CSV files
- **Content**: Synthetic social media posts with metadata
- **Schema**: 
  - `id`: Unique post identifier
  - `text`: Post content
  - `username`: User handle
  - `platform`: Social media platform
  - `timestamp`: Post creation time
  - `likes`, `shares`, `comments`: Engagement metrics
  - `sentiment_label`: Ground truth sentiment
  - `sentiment_score`: Sentiment confidence score

#### Processed Data Storage
- **Location**: `data/processed/`
- **Format**: NumPy arrays, CSV files
- **Content**: Preprocessed and engineered features
- **Files**:
  - `processed_social_media_data.csv`: Cleaned dataset
  - `features_engineered_data.csv`: Feature-rich dataset
  - `X_train.npy`, `X_test.npy`: Feature matrices
  - `y_train.npy`, `y_test.npy`: Label arrays

### 2. ML Model Layer

#### Model Storage
- **Location**: `models/`
- **Format**: Pickle files
- **Components**:
  - `sentiment_model.pkl`: Best trained model
  - `sentiment_model_metadata.pkl`: Model metadata
  - `feature_engineering_tfidf.pkl`: TF-IDF vectorizer
  - `feature_engineering_count.pkl`: Count vectorizer
  - `feature_engineering_scaler.pkl`: Feature scaler
  - `feature_engineering_label_encoder.pkl`: Label encoder

#### Model Architecture
```
Input Layer (Text + Features)
    │
    ▼
Feature Engineering Pipeline
    ├─ Text Preprocessing
    ├─ TF-IDF Vectorization (5000 features)
    ├─ Count Vectorization (2500 features)
    └─ Statistical Features (28 features)
    │
    ▼
Ensemble Model (Best performing)
    ├─ Algorithm: XGBoost / Random Forest
    ├─ Hyperparameter Tuning: GridSearchCV
    └─ Cross-Validation: 5-fold CV
    │
    ▼
Output Layer
    ├─ Sentiment Prediction (Positive/Negative/Neutral)
    ├─ Confidence Score (0-1)
    └─ Probability Distribution
```

### 3. API Layer

#### Prediction Engine (`src/predict.py`)
- **Real-time Prediction**: Single text analysis
- **Batch Processing**: Multiple texts simultaneously
- **Feature Importance**: Model interpretability
- **Error Handling**: Robust exception management

#### Key Classes:
- `SentimentPredictor`: Main prediction interface
- `BatchProcessor`: Large-scale data processing

### 4. Frontend Layer

#### Streamlit Dashboard (`app/dashboard.py`)
- **Single Text Analysis**: Individual post sentiment
- **Batch Analysis**: CSV file processing
- **Real-time Monitoring**: Live sentiment tracking
- **Model Performance**: Metrics and visualizations

## Data Flow Architecture

### Training Pipeline
```
Data Generation → Preprocessing → Feature Engineering → Model Training → Evaluation → Model Deployment
```

### Inference Pipeline
```
Input Text → Preprocessing → Feature Extraction → Model Prediction → Post-processing → Results
```

### Real-time Processing
```
Dashboard Input → API Request → Prediction Engine → Model Inference → Response → Visualization
```

## Technology Stack

### Core Technologies
- **Python 3.8+**: Primary programming language
- **Scikit-learn**: Machine learning framework
- **Streamlit**: Dashboard framework
- **Pandas**: Data manipulation
- **NumPy**: Numerical computing

### ML/NLP Libraries
- **NLTK**: Natural language processing
- **TextBlob**: Text processing utilities
- **XGBoost**: Gradient boosting
- **TensorFlow**: Deep learning (optional)

### Visualization
- **Plotly**: Interactive charts
- **Matplotlib**: Static plots
- **Seaborn**: Statistical visualization
- **WordCloud**: Text visualization

## Security Architecture

### Data Privacy
- **Local Processing**: No external API calls for sensitive data
- **Data Encryption**: Optional encryption for stored models
- **Access Control**: Role-based access for enterprise deployment

### Model Security
- **Model Validation**: Input validation and sanitization
- **Error Handling**: Graceful failure without exposing internals
- **Logging**: Comprehensive audit trails

## Performance Architecture

### Scalability Design
- **Horizontal Scaling**: Stateless API design
- **Caching**: Model and feature caching
- **Batch Processing**: Efficient bulk operations
- **Async Processing**: Non-blocking operations

### Optimization Strategies
- **Vectorization**: NumPy-based operations
- **Feature Selection**: Optimal feature subset
- **Model Compression**: Reduced model size
- **Memory Management**: Efficient data structures

## Deployment Architecture

### Development Environment
```
Local Machine
├── Python Environment
├── Jupyter Notebooks
├── Streamlit Development Server
└── Local File System
```

### Production Environment
```
Cloud/Server
├── Docker Container
├── Streamlit Server
├── Model Serving
├── Load Balancer
└── Monitoring
```

### Deployment Options
1. **Local Deployment**: Direct Python execution
2. **Docker Deployment**: Containerized application
3. **Cloud Deployment**: AWS, GCP, Azure
4. **Streamlit Cloud**: Managed deployment

## Monitoring Architecture

### System Monitoring
- **Performance Metrics**: Response time, throughput
- **Resource Usage**: CPU, memory, disk
- **Error Tracking**: Exception logging
- **Health Checks**: Service availability

### Model Monitoring
- **Prediction Quality**: Confidence scores
- **Data Drift**: Input distribution changes
- **Model Drift**: Performance degradation
- **Feedback Loop**: User correction integration

## Integration Architecture

### API Endpoints
```
POST /predict/single          # Single text prediction
POST /predict/batch           # Batch prediction
GET  /model/info             # Model information
GET  /health                 # Health check
```

### External Integrations
- **Social Media APIs**: Twitter, Reddit, Instagram (future)
- **Database Systems**: PostgreSQL, MongoDB (future)
- **Message Queues**: Redis, RabbitMQ (future)
- **Monitoring Tools**: Prometheus, Grafana (future)

## Quality Assurance Architecture

### Testing Strategy
- **Unit Tests**: Individual component testing
- **Integration Tests**: End-to-end pipeline testing
- **Performance Tests**: Load and stress testing
- **Model Tests**: Accuracy and validation testing

### Code Quality
- **Linting**: PEP 8 compliance
- **Type Hints**: Python type annotations
- **Documentation**: Comprehensive docstrings
- **Version Control**: Git workflow

## Future Architecture Enhancements

### Microservices Architecture
```
API Gateway
    │
    ├─ Data Service
    ├─ Model Service
    ├─ Prediction Service
    └─ Analytics Service
```

### Event-Driven Architecture
```
Event Bus
    │
    ├─ Data Ingestion
    ├─ Model Training
    ├─ Prediction Processing
    └─ Analytics Processing
```

### Cloud-Native Architecture
- **Kubernetes**: Container orchestration
- **Serverless**: AWS Lambda functions
- **Managed Services**: AWS SageMaker, Google AI Platform
- **Data Lakes**: S3, Google Cloud Storage

## Architecture Decisions

### Design Principles
1. **Modularity**: Loose coupling between components
2. **Scalability**: Horizontal scaling capabilities
3. **Maintainability**: Clean code and documentation
4. **Extensibility**: Easy to add new features
5. **Performance**: Optimized for speed and efficiency

### Technology Choices
- **Python**: Rich ML ecosystem and libraries
- **Scikit-learn**: Proven ML framework
- **Streamlit**: Rapid dashboard development
- **Pandas**: Efficient data manipulation
- **NumPy**: High-performance numerical computing

### Trade-offs
- **Interpretability vs. Performance**: Chose ensemble models over deep learning
- **Speed vs. Accuracy**: Optimized for real-time inference
- **Complexity vs. Maintainability**: Balanced feature engineering
- **Cost vs. Scalability**: Designed for cost-effective deployment

---

This architecture document provides a comprehensive overview of the system design, technology choices, and future enhancement plans for the Social Media Sentiment Analysis Dashboard.
