#!/usr/bin/env python3
"""
Training script for the Financial Chatbot.

This script trains the financial chatbot models including intent classification
and sentiment analysis components.
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report
import joblib
import yaml

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.models.chatbot import FinancialChatbot, IntentType
from src.data.preprocessing import FinancialTextPreprocessor, FinancialFeatureExtractor, FinancialDataLoader
from src.utils.evaluation import FinancialNLPEvaluator, FinancialModelComparator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def prepare_training_data(data_loader: FinancialDataLoader) -> Tuple[List[str], List[str]]:
    """
    Prepare training data for intent classification.
    
    Args:
        data_loader: Data loader instance
        
    Returns:
        Tuple of (texts, labels)
    """
    # Load chat interaction data
    chat_df = data_loader.load_chat_interactions()
    
    if chat_df.empty:
        logger.warning("No chat data available. Creating synthetic training data.")
        return create_synthetic_training_data()
    
    # Extract texts and labels
    texts = chat_df['query'].tolist()
    labels = chat_df['intent'].tolist()
    
    logger.info(f"Loaded {len(texts)} training samples")
    return texts, labels


def create_synthetic_training_data() -> Tuple[List[str], List[str]]:
    """Create synthetic training data for demonstration."""
    synthetic_data = [
        # Greeting intents
        ("Hello, how are you?", "greeting"),
        ("Hi there!", "greeting"),
        ("Good morning", "greeting"),
        ("Hey, what's up?", "greeting"),
        
        # Account balance intents
        ("What's my account balance?", "account_balance"),
        ("Check my balance", "account_balance"),
        ("How much money do I have?", "account_balance"),
        ("Show me my current balance", "account_balance"),
        
        # Loan status intents
        ("What's the status of my loan?", "loan_status"),
        ("Check my loan application", "loan_status"),
        ("When will my loan be approved?", "loan_status"),
        ("Loan application status", "loan_status"),
        
        # Investment advice intents
        ("I need investment advice", "investment_advice"),
        ("What should I invest in?", "investment_advice"),
        ("Help me with my portfolio", "investment_advice"),
        ("Investment recommendations", "investment_advice"),
        
        # Market sentiment intents
        ("How is the market sentiment?", "market_sentiment"),
        ("What's the market outlook?", "market_sentiment"),
        ("Market sentiment analysis", "market_sentiment"),
        ("Is the market bullish or bearish?", "market_sentiment"),
        
        # Financial news intents
        ("What's the latest financial news?", "financial_news"),
        ("Show me financial news", "financial_news"),
        ("Market news updates", "financial_news"),
        ("Financial headlines", "financial_news"),
        
        # Portfolio analysis intents
        ("Analyze my portfolio", "portfolio_analysis"),
        ("Portfolio performance review", "portfolio_analysis"),
        ("How is my portfolio doing?", "portfolio_analysis"),
        ("Portfolio optimization", "portfolio_analysis"),
        
        # Risk assessment intents
        ("Assess my investment risk", "risk_assessment"),
        ("What's my risk tolerance?", "risk_assessment"),
        ("Risk analysis for my portfolio", "risk_assessment"),
        ("How risky are my investments?", "risk_assessment"),
    ]
    
    texts, labels = zip(*synthetic_data)
    logger.info(f"Created {len(texts)} synthetic training samples")
    return list(texts), list(labels)


def train_intent_classifier(
    texts: List[str],
    labels: List[str],
    config: Dict[str, Any]
) -> Tuple[Any, FinancialFeatureExtractor, FinancialTextPreprocessor]:
    """
    Train intent classification models.
    
    Args:
        texts: Training texts
        labels: Training labels
        config: Configuration dictionary
        
    Returns:
        Tuple of (best_model, feature_extractor, preprocessor)
    """
    # Initialize components
    preprocessor = FinancialTextPreprocessor()
    feature_extractor = FinancialFeatureExtractor(
        max_features=config['features']['max_features']
    )
    
    # Extract features
    logger.info("Extracting features...")
    X = feature_extractor.extract_all_features(texts, preprocessor)
    
    # Encode labels
    from sklearn.preprocessing import LabelEncoder
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(labels)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config['data']['test_split'], 
        random_state=config['data']['random_seed'], stratify=y
    )
    
    logger.info(f"Training set: {X_train.shape}, Test set: {X_test.shape}")
    
    # Initialize models
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'SVM': SVC(random_state=42, probability=True)
    }
    
    # Train and evaluate models
    evaluator = FinancialNLPEvaluator()
    comparator = FinancialModelComparator()
    
    best_model = None
    best_score = 0
    
    for name, model in models.items():
        logger.info(f"Training {name}...")
        
        # Train model
        model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test)
        metrics = evaluator.evaluate_classification(y_test, y_pred)
        
        score = metrics['accuracy']
        logger.info(f"{name} accuracy: {score:.3f}")
        
        if score > best_score:
            best_score = score
            best_model = model
    
    logger.info(f"Best model: {type(best_model).__name__} with accuracy: {best_score:.3f}")
    
    # Add label encoder to feature extractor
    feature_extractor.label_encoder = label_encoder
    
    return best_model, feature_extractor, preprocessor


def save_models(
    model: Any,
    feature_extractor: FinancialFeatureExtractor,
    preprocessor: FinancialTextPreprocessor,
    output_dir: str = "models"
) -> None:
    """
    Save trained models and components.
    
    Args:
        model: Trained model
        feature_extractor: Feature extractor
        preprocessor: Text preprocessor
        output_dir: Output directory
    """
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Save model
    joblib.dump(model, output_path / "intent_classifier.pkl")
    
    # Save feature extractor
    joblib.dump(feature_extractor, output_path / "feature_extractor.pkl")
    
    # Save preprocessor
    joblib.dump(preprocessor, output_path / "preprocessor.pkl")
    
    logger.info(f"Models saved to {output_dir}")


def main() -> None:
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train Financial Chatbot")
    parser.add_argument(
        "--config", 
        type=str, 
        default="configs/default.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data",
        help="Data directory"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="models",
        help="Output directory for models"
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Set random seeds
    np.random.seed(config['data']['random_seed'])
    
    logger.info("Starting Financial Chatbot training...")
    
    # Initialize data loader
    data_loader = FinancialDataLoader(args.data_dir)
    
    # Prepare training data
    texts, labels = prepare_training_data(data_loader)
    
    # Train intent classifier
    model, feature_extractor, preprocessor = train_intent_classifier(
        texts, labels, config
    )
    
    # Save models
    save_models(model, feature_extractor, preprocessor, args.output_dir)
    
    logger.info("Training completed successfully!")


if __name__ == "__main__":
    main()
