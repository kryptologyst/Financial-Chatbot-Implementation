"""
Data processing and feature extraction for financial text analysis.

This module handles data loading, preprocessing, and feature extraction
for financial documents, news articles, and chat interactions.
"""

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import LabelEncoder
import spacy
from transformers import AutoTokenizer
import torch

logger = logging.getLogger(__name__)


class FinancialTextPreprocessor:
    """Preprocess financial text data for analysis."""
    
    def __init__(self, language_model: str = "en_core_web_sm") -> None:
        """
        Initialize the text preprocessor.
        
        Args:
            language_model: Spacy language model to use
        """
        try:
            self.nlp = spacy.load(language_model)
            logger.info(f"Loaded spacy model: {language_model}")
        except OSError:
            logger.warning(f"Spacy model {language_model} not found. Install with: python -m spacy download {language_model}")
            self.nlp = None
        
        # Financial-specific patterns
        self.financial_patterns = {
            "currency": r"\$[\d,]+\.?\d*|\d+\.?\d*\s*(dollars?|USD|EUR|GBP|YEN)",
            "percentage": r"\d+\.?\d*\s*%",
            "stock_symbol": r"\b[A-Z]{1,5}\b",
            "company": r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(Inc|Corp|LLC|Ltd|Company|Co)\b",
            "amount": r"\b\d{1,3}(?:,\d{3})*(?:\.\d{2})?\b",
            "date": r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
            "time": r"\b\d{1,2}:\d{2}\s*(AM|PM|am|pm)?\b"
        }
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text.
        
        Args:
            text: Raw text input
            
        Returns:
            Cleaned text
        """
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s.,!?$%]', '', text)
        
        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '', text)
        
        return text.strip()
    
    def extract_financial_entities(self, text: str) -> Dict[str, List[str]]:
        """
        Extract financial entities from text.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary mapping entity types to lists of extracted entities
        """
        entities = {}
        
        for entity_type, pattern in self.financial_patterns.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            entities[entity_type] = list(set(matches))  # Remove duplicates
        
        return entities
    
    def extract_pos_features(self, text: str) -> Dict[str, int]:
        """
        Extract part-of-speech features using spacy.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with POS feature counts
        """
        if not self.nlp:
            return {}
        
        doc = self.nlp(text)
        
        pos_counts = {}
        for token in doc:
            if not token.is_stop and not token.is_punct:
                pos_counts[token.pos_] = pos_counts.get(token.pos_, 0) + 1
        
        return pos_counts
    
    def extract_named_entities(self, text: str) -> List[str]:
        """
        Extract named entities using spacy.
        
        Args:
            text: Input text
            
        Returns:
            List of named entities
        """
        if not self.nlp:
            return []
        
        doc = self.nlp(text)
        entities = []
        
        for ent in doc.ents:
            entities.append(f"{ent.label_}: {ent.text}")
        
        return entities
    
    def preprocess_document(self, text: str) -> Dict[str, Any]:
        """
        Comprehensive preprocessing of a financial document.
        
        Args:
            text: Raw document text
            
        Returns:
            Dictionary with processed features
        """
        cleaned_text = self.clean_text(text)
        
        features = {
            "cleaned_text": cleaned_text,
            "original_length": len(text),
            "cleaned_length": len(cleaned_text),
            "word_count": len(cleaned_text.split()),
            "sentence_count": len(re.split(r'[.!?]+', cleaned_text)),
            "financial_entities": self.extract_financial_entities(text),
            "pos_features": self.extract_pos_features(cleaned_text),
            "named_entities": self.extract_named_entities(text)
        }
        
        return features


class FinancialFeatureExtractor:
    """Extract features from financial text for ML models."""
    
    def __init__(self, max_features: int = 10000) -> None:
        """
        Initialize the feature extractor.
        
        Args:
            max_features: Maximum number of features for vectorizers
        """
        self.max_features = max_features
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )
        self.count_vectorizer = CountVectorizer(
            max_features=max_features,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )
        self.label_encoder = LabelEncoder()
        self.is_fitted = False
    
    def extract_text_features(self, texts: List[str]) -> np.ndarray:
        """
        Extract TF-IDF features from texts.
        
        Args:
            texts: List of text documents
            
        Returns:
            TF-IDF feature matrix
        """
        if not self.is_fitted:
            self.tfidf_vectorizer.fit(texts)
            self.is_fitted = True
        
        return self.tfidf_vectorizer.transform(texts).toarray()
    
    def extract_count_features(self, texts: List[str]) -> np.ndarray:
        """
        Extract count-based features from texts.
        
        Args:
            texts: List of text documents
            
        Returns:
            Count feature matrix
        """
        return self.count_vectorizer.fit_transform(texts).toarray()
    
    def extract_linguistic_features(self, texts: List[str], preprocessor: FinancialTextPreprocessor) -> np.ndarray:
        """
        Extract linguistic features from texts.
        
        Args:
            texts: List of text documents
            preprocessor: Text preprocessor instance
            
        Returns:
            Linguistic feature matrix
        """
        features = []
        
        for text in texts:
            processed = preprocessor.preprocess_document(text)
            
            # Basic text features
            text_features = [
                processed["word_count"],
                processed["sentence_count"],
                processed["cleaned_length"] / max(processed["original_length"], 1),
                len(processed["financial_entities"]["currency"]),
                len(processed["financial_entities"]["percentage"]),
                len(processed["financial_entities"]["stock_symbol"]),
                len(processed["financial_entities"]["company"]),
                len(processed["named_entities"])
            ]
            
            # POS features
            pos_features = [
                processed["pos_features"].get("NOUN", 0),
                processed["pos_features"].get("VERB", 0),
                processed["pos_features"].get("ADJ", 0),
                processed["pos_features"].get("ADV", 0),
                processed["pos_features"].get("PROPN", 0)
            ]
            
            features.append(text_features + pos_features)
        
        return np.array(features)
    
    def extract_all_features(self, texts: List[str], preprocessor: FinancialTextPreprocessor) -> np.ndarray:
        """
        Extract all available features from texts.
        
        Args:
            texts: List of text documents
            preprocessor: Text preprocessor instance
            
        Returns:
            Combined feature matrix
        """
        # Extract different types of features
        tfidf_features = self.extract_text_features(texts)
        linguistic_features = self.extract_linguistic_features(texts, preprocessor)
        
        # Combine features
        combined_features = np.hstack([tfidf_features, linguistic_features])
        
        return combined_features


class FinancialDataLoader:
    """Load and process financial datasets."""
    
    def __init__(self, data_dir: str = "data") -> None:
        """
        Initialize the data loader.
        
        Args:
            data_dir: Directory containing data files
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
    
    def load_financial_news(self, file_path: Optional[str] = None) -> pd.DataFrame:
        """
        Load financial news dataset.
        
        Args:
            file_path: Path to news data file
            
        Returns:
            DataFrame with financial news data
        """
        if file_path is None:
            file_path = self.data_dir / "financial_news.csv"
        
        if not Path(file_path).exists():
            logger.warning(f"News data file not found: {file_path}. Creating sample data.")
            return self._create_sample_news_data()
        
        try:
            df = pd.read_csv(file_path)
            logger.info(f"Loaded financial news data: {df.shape}")
            return df
        except Exception as e:
            logger.error(f"Error loading news data: {e}")
            return self._create_sample_news_data()
    
    def load_chat_interactions(self, file_path: Optional[str] = None) -> pd.DataFrame:
        """
        Load chat interaction dataset.
        
        Args:
            file_path: Path to chat data file
            
        Returns:
            DataFrame with chat interaction data
        """
        if file_path is None:
            file_path = self.data_dir / "chat_interactions.csv"
        
        if not Path(file_path).exists():
            logger.warning(f"Chat data file not found: {file_path}. Creating sample data.")
            return self._create_sample_chat_data()
        
        try:
            df = pd.read_csv(file_path)
            logger.info(f"Loaded chat interaction data: {df.shape}")
            return df
        except Exception as e:
            logger.error(f"Error loading chat data: {e}")
            return self._create_sample_chat_data()
    
    def _create_sample_news_data(self) -> pd.DataFrame:
        """Create sample financial news data for demonstration."""
        sample_news = [
            {
                "headline": "Stock Market Rises on Positive Economic Data",
                "content": "The stock market showed strong gains today following the release of positive economic indicators. Major indices rose by 2-3% as investors responded favorably to the latest employment and GDP data.",
                "sentiment": "positive",
                "date": "2024-01-15",
                "source": "Financial Times"
            },
            {
                "headline": "Federal Reserve Hints at Interest Rate Cuts",
                "content": "The Federal Reserve signaled potential interest rate cuts in the coming months, citing concerns about economic growth. This announcement led to increased volatility in bond markets.",
                "sentiment": "negative",
                "date": "2024-01-16",
                "source": "Wall Street Journal"
            },
            {
                "headline": "Tech Stocks Lead Market Rally",
                "content": "Technology stocks led a broad market rally today, with major tech companies reporting strong quarterly earnings. The NASDAQ composite index gained over 4%.",
                "sentiment": "positive",
                "date": "2024-01-17",
                "source": "Bloomberg"
            },
            {
                "headline": "Banking Sector Faces Regulatory Challenges",
                "content": "Major banks are facing increased regulatory scrutiny following recent policy changes. Banking stocks declined as investors assessed the potential impact on profitability.",
                "sentiment": "negative",
                "date": "2024-01-18",
                "source": "Reuters"
            },
            {
                "headline": "Cryptocurrency Market Shows Mixed Signals",
                "content": "The cryptocurrency market exhibited mixed performance today, with Bitcoin gaining 5% while other major cryptocurrencies showed varying results. Market analysts remain cautious about the sector's outlook.",
                "sentiment": "neutral",
                "date": "2024-01-19",
                "source": "CoinDesk"
            }
        ]
        
        df = pd.DataFrame(sample_news)
        df.to_csv(self.data_dir / "financial_news.csv", index=False)
        logger.info("Created sample financial news data")
        return df
    
    def _create_sample_chat_data(self) -> pd.DataFrame:
        """Create sample chat interaction data for demonstration."""
        sample_chats = [
            {
                "query": "Hello, how are you?",
                "intent": "greeting",
                "response": "Hello! I'm your financial research assistant. How can I help you today?",
                "sentiment": "neutral",
                "timestamp": "2024-01-15 10:00:00"
            },
            {
                "query": "What's my account balance?",
                "intent": "account_balance",
                "response": "I can help analyze account balance patterns, but I don't have access to real account data. This is for research purposes only.",
                "sentiment": "neutral",
                "timestamp": "2024-01-15 10:05:00"
            },
            {
                "query": "How is the market sentiment today?",
                "intent": "market_sentiment",
                "response": "I can analyze market sentiment using news data, social media, and financial reports.",
                "sentiment": "neutral",
                "timestamp": "2024-01-15 10:10:00"
            },
            {
                "query": "I want investment advice for my portfolio",
                "intent": "investment_advice",
                "response": "I can provide educational information about investment strategies and portfolio analysis for research purposes.",
                "sentiment": "neutral",
                "timestamp": "2024-01-15 10:15:00"
            },
            {
                "query": "What's the latest financial news?",
                "intent": "financial_news",
                "response": "I can process and analyze financial news articles, earnings reports, and market updates.",
                "sentiment": "neutral",
                "timestamp": "2024-01-15 10:20:00"
            }
        ]
        
        df = pd.DataFrame(sample_chats)
        df.to_csv(self.data_dir / "chat_interactions.csv", index=False)
        logger.info("Created sample chat interaction data")
        return df


def create_sample_datasets(data_dir: str = "data") -> None:
    """
    Create sample datasets for demonstration.
    
    Args:
        data_dir: Directory to save sample data
    """
    loader = FinancialDataLoader(data_dir)
    
    # Create sample datasets
    news_df = loader._create_sample_news_data()
    chat_df = loader._create_sample_chat_data()
    
    logger.info(f"Created sample datasets in {data_dir}")
    logger.info(f"News data: {news_df.shape}")
    logger.info(f"Chat data: {chat_df.shape}")


if __name__ == "__main__":
    # Create sample datasets
    create_sample_datasets()
    
    # Test preprocessing
    preprocessor = FinancialTextPreprocessor()
    extractor = FinancialFeatureExtractor()
    
    sample_texts = [
        "The stock market rose 2.5% today on positive earnings reports.",
        "Apple Inc. announced record quarterly revenue of $123 billion.",
        "Federal Reserve considers interest rate cuts amid economic uncertainty."
    ]
    
    print("Sample preprocessing results:")
    for text in sample_texts:
        features = preprocessor.preprocess_document(text)
        print(f"\nText: {text}")
        print(f"Cleaned: {features['cleaned_text']}")
        print(f"Financial entities: {features['financial_entities']}")
        print(f"POS features: {features['pos_features']}")
