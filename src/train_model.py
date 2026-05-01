"""
Model Training for Social Media Sentiment Analysis
Trains and evaluates multiple ML models for sentiment classification
"""

import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score
)
from sklearn.model_selection import cross_val_score, GridSearchCV
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

class ModelTrainer:
    """
    Comprehensive model training and evaluation class
    """
    
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.model_scores = {}
        self.label_encoder = None
        
    def initialize_models(self):
        """Initialize multiple ML models"""
        self.models = {
            'Logistic Regression': LogisticRegression(
                random_state=42, max_iter=1000, class_weight='balanced'
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=100, random_state=42, class_weight='balanced'
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=100, random_state=42
            ),
            'XGBoost': xgb.XGBClassifier(
                random_state=42, eval_metric='mlogloss'
            ),
            'Naive Bayes': MultinomialNB(alpha=1.0),
            'SVM': SVC(
                random_state=42, probability=True, class_weight='balanced'
            )
        }
        
    def load_data(self):
        """Load preprocessed data and splits"""
        try:
            X_train = np.load("../data/processed/X_train.npy")
            X_test = np.load("../data/processed/X_test.npy")
            y_train = np.load("../data/processed/y_train.npy")
            y_test = np.load("../data/processed/y_test.npy")
            
            # Load label encoder
            with open("../models/feature_engineering_label_encoder.pkl", 'rb') as f:
                self.label_encoder = pickle.load(f)
            
            print(f"Data loaded successfully:")
            print(f"X_train shape: {X_train.shape}")
            print(f"X_test shape: {X_test.shape}")
            print(f"y_train shape: {y_train.shape}")
            print(f"y_test shape: {y_test.shape}")
            
            return X_train, X_test, y_train, y_test
            
        except FileNotFoundError as e:
            print(f"Error loading data: {e}")
            print("Please run feature_engineering.py first.")
            return None, None, None, None
    
    def evaluate_model(self, model, X_train, X_test, y_train, y_test, model_name):
        """
        Evaluate a single model with comprehensive metrics
        """
        print(f"\nTraining {model_name}...")
        
        # Train the model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Get probability predictions
        y_test_proba = model.predict_proba(X_test)
        
        # Calculate metrics
        train_accuracy = accuracy_score(y_train, y_train_pred)
        test_accuracy = accuracy_score(y_test, y_test_pred)
        
        precision = precision_score(y_test, y_test_pred, average='weighted')
        recall = recall_score(y_test, y_test_pred, average='weighted')
        f1 = f1_score(y_test, y_test_pred, average='weighted')
        
        # Cross-validation score
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
        
        # Store results
        results = {
            'model': model,
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'y_test_pred': y_test_pred,
            'y_test_proba': y_test_proba
        }
        
        # Print results
        print(f"Training Accuracy: {train_accuracy:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        print(f"CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        return results
    
    def train_all_models(self, X_train, X_test, y_train, y_test):
        """
        Train and evaluate all models
        """
        print("Starting model training...")
        
        self.initialize_models()
        
        for model_name, model in self.models.items():
            try:
                results = self.evaluate_model(
                    model, X_train, X_test, y_train, y_test, model_name
                )
                self.model_scores[model_name] = results
                
            except Exception as e:
                print(f"Error training {model_name}: {e}")
                continue
        
        # Select best model based on test accuracy
        if self.model_scores:
            self.best_model_name = max(
                self.model_scores.keys(), 
                key=lambda x: self.model_scores[x]['test_accuracy']
            )
            self.best_model = self.model_scores[self.best_model_name]['model']
            
            print(f"\nBest Model: {self.best_model_name}")
            print(f"Best Test Accuracy: {self.model_scores[self.best_model_name]['test_accuracy']:.4f}")
    
    def hyperparameter_tuning(self, X_train, y_train, model_name='Random Forest'):
        """
        Perform hyperparameter tuning for the best model
        """
        print(f"\nPerforming hyperparameter tuning for {model_name}...")
        
        if model_name == 'Random Forest':
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
            model = RandomForestClassifier(random_state=42, class_weight='balanced')
            
        elif model_name == 'XGBoost':
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 6, 10],
                'learning_rate': [0.01, 0.1, 0.2],
                'subsample': [0.8, 0.9, 1.0]
            }
            model = xgb.XGBClassifier(random_state=42, eval_metric='mlogloss')
            
        elif model_name == 'Logistic Regression':
            param_grid = {
                'C': [0.1, 1, 10],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'saga']
            }
            model = LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')
            
        else:
            print(f"No hyperparameter tuning defined for {model_name}")
            return
        
        # Perform grid search
        grid_search = GridSearchCV(
            model, param_grid, cv=3, scoring='accuracy', n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
        
        # Update best model
        self.best_model = grid_search.best_estimator_
        self.best_model_name = f"{model_name} (Tuned)"
        
        # Evaluate tuned model
        y_test_pred = self.best_model.predict(X_test)
        test_accuracy = accuracy_score(y_test, y_test_pred)
        print(f"Tuned model test accuracy: {test_accuracy:.4f}")
    
    def generate_classification_report(self, y_test, y_pred, model_name):
        """
        Generate detailed classification report
        """
        print(f"\nClassification Report for {model_name}:")
        print("=" * 50)
        
        # Get class names
        class_names = self.label_encoder.classes_
        
        # Generate report
        report = classification_report(
            y_test, y_pred, target_names=class_names, output_dict=True
        )
        
        # Print formatted report
        print(classification_report(y_test, y_pred, target_names=class_names))
        
        return report
    
    def plot_confusion_matrix(self, y_test, y_pred, model_name):
        """
        Plot confusion matrix
        """
        plt.figure(figsize=(8, 6))
        
        # Get class names
        class_names = self.label_encoder.classes_
        
        # Create confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        # Plot
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title(f'Confusion Matrix - {model_name}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        
        # Save plot
        plt.savefig(f'../outputs/plots/confusion_matrix_{model_name.replace(" ", "_").lower()}.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_model_comparison(self):
        """
        Plot comparison of all models
        """
        if not self.model_scores:
            print("No model scores to plot")
            return
        
        # Prepare data for plotting
        models = list(self.model_scores.keys())
        test_accuracies = [self.model_scores[model]['test_accuracy'] for model in models]
        cv_means = [self.model_scores[model]['cv_mean'] for model in models]
        cv_stds = [self.model_scores[model]['cv_std'] for model in models]
        
        # Create plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Test accuracy comparison
        bars1 = ax1.bar(models, test_accuracies, color='skyblue', alpha=0.7)
        ax1.set_title('Test Accuracy Comparison')
        ax1.set_ylabel('Accuracy')
        ax1.set_ylim(0, 1)
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, acc in zip(bars1, test_accuracies):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{acc:.3f}', ha='center', va='bottom')
        
        # Cross-validation comparison
        bars2 = ax2.bar(models, cv_means, yerr=cv_stds, color='lightgreen', 
                       alpha=0.7, capsize=5)
        ax2.set_title('Cross-Validation Scores')
        ax2.set_ylabel('CV Mean Accuracy')
        ax2.set_ylim(0, 1)
        ax2.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, cv_mean in zip(bars2, cv_means):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{cv_mean:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('../outputs/plots/model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_model(self, filepath):
        """
        Save the best trained model
        """
        if self.best_model is None:
            print("No model to save")
            return
        
        with open(filepath, 'wb') as f:
            pickle.dump(self.best_model, f)
        
        print(f"Best model saved to {filepath}")
        
        # Save model metadata
        metadata = {
            'model_name': self.best_model_name,
            'model_scores': self.model_scores,
            'label_encoder': self.label_encoder
        }
        
        with open(filepath.replace('.pkl', '_metadata.pkl'), 'wb') as f:
            pickle.dump(metadata, f)
    
    def load_model(self, filepath):
        """
        Load a trained model
        """
        with open(filepath, 'rb') as f:
            self.best_model = pickle.load(f)
        
        # Load metadata
        with open(filepath.replace('.pkl', '_metadata.pkl'), 'rb') as f:
            metadata = pickle.load(f)
        
        self.best_model_name = metadata['model_name']
        self.model_scores = metadata['model_scores']
        self.label_encoder = metadata['label_encoder']
        
        print(f"Model loaded from {filepath}")
        print(f"Model name: {self.best_model_name}")

def main():
    """Main function to run model training pipeline"""
    
    # Initialize trainer
    trainer = ModelTrainer()
    
    # Load data
    X_train, X_test, y_train, y_test = trainer.load_data()
    
    if X_train is None:
        return
    
    # Train all models
    trainer.train_all_models(X_train, X_test, y_train, y_test)
    
    # Generate classification report for best model
    if trainer.best_model:
        y_test_pred = trainer.model_scores[trainer.best_model_name]['y_test_pred']
        trainer.generate_classification_report(y_test, y_test_pred, trainer.best_model_name)
        
        # Plot confusion matrix
        trainer.plot_confusion_matrix(y_test, y_test_pred, trainer.best_model_name)
    
    # Plot model comparison
    trainer.plot_model_comparison()
    
    # Perform hyperparameter tuning on best model
    if trainer.best_model_name:
        base_model_name = trainer.best_model_name.replace(" (Tuned)", "")
        trainer.hyperparameter_tuning(X_train, y_train, base_model_name)
    
    # Save the best model
    trainer.save_model("../models/sentiment_model.pkl")
    
    print("\nModel training completed successfully!")
    print(f"Best model: {trainer.best_model_name}")
    print("Files saved:")
    print("- sentiment_model.pkl")
    print("- sentiment_model_metadata.pkl")
    print("- confusion_matrix_*.png")
    print("- model_comparison.png")

if __name__ == "__main__":
    main()
