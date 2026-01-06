"""
Test suite for the Financial Chatbot Implementation.

This module contains comprehensive tests for all components of the
financial chatbot system.
"""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import Mock, patch

# Import modules to test
from src.models.chatbot import (
    FinancialChatbot, 
    IntentType, 
    FinancialIntentClassifier,
    SentimentAnalyzer,
    FinancialEntityExtractor,
    ResponseGenerator,
    ChatResponse
)
from src.data.preprocessing import (
    FinancialTextPreprocessor,
    FinancialFeatureExtractor,
    FinancialDataLoader
)
from src.utils.evaluation import (
    FinancialNLPEvaluator,
    FinancialModelComparator
)


class TestFinancialIntentClassifier:
    """Test the financial intent classifier."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.classifier = FinancialIntentClassifier()
    
    def test_greeting_classification(self):
        """Test greeting intent classification."""
        intent, confidence = self.classifier.classify("Hello, how are you?")
        assert intent == IntentType.GREETING
        assert confidence > 0
    
    def test_account_balance_classification(self):
        """Test account balance intent classification."""
        intent, confidence = self.classifier.classify("What's my account balance?")
        assert intent == IntentType.ACCOUNT_BALANCE
        assert confidence > 0
    
    def test_investment_advice_classification(self):
        """Test investment advice intent classification."""
        intent, confidence = self.classifier.classify("I need investment advice")
        assert intent == IntentType.INVESTMENT_ADVICE
        assert confidence > 0
    
    def test_default_classification(self):
        """Test default intent classification."""
        intent, confidence = self.classifier.classify("Random text that doesn't match any pattern")
        assert intent == IntentType.DEFAULT
        assert confidence == 0.0


class TestFinancialTextPreprocessor:
    """Test the financial text preprocessor."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.preprocessor = FinancialTextPreprocessor()
    
    def test_clean_text(self):
        """Test text cleaning functionality."""
        dirty_text = "Hello!!! This is a test with   extra spaces and UPPERCASE."
        cleaned = self.preprocessor.clean_text(dirty_text)
        assert "!!!" not in cleaned
        assert "   " not in cleaned
        assert cleaned.islower()
    
    def test_extract_financial_entities(self):
        """Test financial entity extraction."""
        text = "Apple Inc. reported $123 billion in revenue, up 5% from last year."
        entities = self.preprocessor.extract_financial_entities(text)
        
        assert "currency" in entities
        assert "company" in entities
        assert "percentage" in entities
        assert "$123 billion" in entities["currency"]
        assert "Apple Inc." in entities["company"]
        assert "5%" in entities["percentage"]
    
    def test_preprocess_document(self):
        """Test comprehensive document preprocessing."""
        text = "The stock market rose 2.5% today on positive earnings reports."
        features = self.preprocessor.preprocess_document(text)
        
        assert "cleaned_text" in features
        assert "word_count" in features
        assert "financial_entities" in features
        assert features["word_count"] > 0
        assert len(features["financial_entities"]["percentage"]) > 0


class TestFinancialFeatureExtractor:
    """Test the financial feature extractor."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.extractor = FinancialFeatureExtractor(max_features=100)
        self.preprocessor = FinancialTextPreprocessor()
    
    def test_extract_text_features(self):
        """Test TF-IDF feature extraction."""
        texts = [
            "The stock market rose today",
            "Bond yields increased significantly",
            "Cryptocurrency prices fell sharply"
        ]
        
        features = self.extractor.extract_text_features(texts)
        assert features.shape[0] == 3
        assert features.shape[1] <= 100
    
    def test_extract_linguistic_features(self):
        """Test linguistic feature extraction."""
        texts = ["The stock market rose 2.5% today"]
        features = self.extractor.extract_linguistic_features(texts, self.preprocessor)
        
        assert features.shape[0] == 1
        assert features.shape[1] >= 8  # At least basic text features
    
    def test_extract_all_features(self):
        """Test combined feature extraction."""
        texts = ["Apple Inc. reported strong earnings"]
        features = self.extractor.extract_all_features(texts, self.preprocessor)
        
        assert features.shape[0] == 1
        assert features.shape[1] > 100  # Combined TF-IDF + linguistic features


class TestFinancialDataLoader:
    """Test the financial data loader."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.loader = FinancialDataLoader("data")
    
    def test_create_sample_news_data(self):
        """Test sample news data creation."""
        df = self.loader._create_sample_news_data()
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0
        assert "headline" in df.columns
        assert "content" in df.columns
        assert "sentiment" in df.columns
    
    def test_create_sample_chat_data(self):
        """Test sample chat data creation."""
        df = self.loader._create_sample_chat_data()
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0
        assert "query" in df.columns
        assert "intent" in df.columns
        assert "response" in df.columns


class TestFinancialNLPEvaluator:
    """Test the financial NLP evaluator."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.evaluator = FinancialNLPEvaluator()
    
    def test_evaluate_classification(self):
        """Test classification evaluation."""
        y_true = np.array([0, 1, 2, 0, 1])
        y_pred = np.array([0, 1, 2, 1, 1])
        
        metrics = self.evaluator.evaluate_classification(y_true, y_pred)
        
        assert "accuracy" in metrics
        assert "precision" in metrics
        assert "recall" in metrics
        assert "f1" in metrics
        assert metrics["accuracy"] >= 0
        assert metrics["accuracy"] <= 1
    
    def test_evaluate_sentiment_analysis(self):
        """Test sentiment analysis evaluation."""
        y_true = np.array([0, 1, 2, 0, 1])  # negative, neutral, positive
        y_pred = np.array([0, 1, 2, 1, 1])
        
        metrics = self.evaluator.evaluate_sentiment_analysis(y_true, y_pred)
        
        assert "sentiment_accuracy" in metrics
        assert "negative_precision" in metrics
        assert "positive_precision" in metrics
    
    def test_generate_evaluation_report(self):
        """Test comprehensive evaluation report generation."""
        y_true = np.array([0, 1, 2])
        y_pred = np.array([0, 1, 2])
        labels = ["negative", "neutral", "positive"]
        
        report = self.evaluator.generate_evaluation_report(
            y_true, y_pred, labels=labels, task_type="sentiment"
        )
        
        assert "summary" in report
        assert "total_samples" in report["summary"]
        assert report["summary"]["total_samples"] == 3


class TestFinancialModelComparator:
    """Test the financial model comparator."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.comparator = FinancialModelComparator()
    
    def test_add_model(self):
        """Test adding models for comparison."""
        mock_model = Mock()
        self.comparator.add_model("test_model", mock_model)
        
        assert "test_model" in self.comparator.models
        assert self.comparator.models["test_model"] == mock_model
    
    def test_compare_models(self):
        """Test model comparison functionality."""
        # Create mock models
        mock_model1 = Mock()
        mock_model1.predict.return_value = np.array([0, 1, 2])
        mock_model1.predict_proba.return_value = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
        
        mock_model2 = Mock()
        mock_model2.predict.return_value = np.array([0, 1, 2])
        mock_model2.predict_proba.return_value = np.array([[0.7, 0.2, 0.1], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7]])
        
        # Add models
        self.comparator.add_model("model1", mock_model1)
        self.comparator.add_model("model2", mock_model2)
        
        # Test data
        X_test = np.random.randn(3, 10)
        y_test = np.array([0, 1, 2])
        
        # Compare models
        results = self.comparator.compare_models(X_test, y_test)
        
        assert isinstance(results, pd.DataFrame)
        assert len(results) == 2
        assert "model" in results.columns
        assert "accuracy" in results.columns


class TestFinancialChatbot:
    """Test the main financial chatbot."""
    
    def setup_method(self):
        """Set up test fixtures."""
        # Mock the sentiment analyzer to avoid loading large models in tests
        with patch('src.models.chatbot.SentimentAnalyzer') as mock_sentiment:
            mock_sentiment.return_value.analyze.return_value = {
                "label": "POSITIVE",
                "score": 0.8,
                "confidence": 0.8
            }
            self.chatbot = FinancialChatbot()
    
    def test_process_query(self):
        """Test query processing."""
        response = self.chatbot.process_query("Hello, how are you?")
        
        assert isinstance(response, ChatResponse)
        assert response.text is not None
        assert response.intent is not None
        assert response.confidence >= 0
        assert response.confidence <= 1
    
    def test_batch_process(self):
        """Test batch query processing."""
        queries = ["Hello", "What's my balance?", "Investment advice"]
        responses = self.chatbot.batch_process(queries)
        
        assert len(responses) == 3
        assert all(isinstance(r, ChatResponse) for r in responses)
    
    def test_evaluate_performance(self):
        """Test performance evaluation."""
        test_data = [
            ("Hello", IntentType.GREETING),
            ("Balance", IntentType.ACCOUNT_BALANCE),
            ("Investment", IntentType.INVESTMENT_ADVICE)
        ]
        
        metrics = self.chatbot.evaluate_performance(test_data)
        
        assert "accuracy" in metrics
        assert "macro_avg_f1" in metrics
        assert "weighted_avg_f1" in metrics
        assert metrics["accuracy"] >= 0
        assert metrics["accuracy"] <= 1


class TestChatResponse:
    """Test the chat response data class."""
    
    def test_chat_response_creation(self):
        """Test chat response creation."""
        response = ChatResponse(
            text="Hello!",
            intent=IntentType.GREETING,
            confidence=0.9,
            sentiment="POSITIVE",
            entities=["greeting"],
            metadata={"timestamp": "2024-01-01"}
        )
        
        assert response.text == "Hello!"
        assert response.intent == IntentType.GREETING
        assert response.confidence == 0.9
        assert response.sentiment == "POSITIVE"
        assert response.entities == ["greeting"]
        assert response.metadata["timestamp"] == "2024-01-01"


# Integration tests
class TestIntegration:
    """Integration tests for the complete system."""
    
    def test_end_to_end_workflow(self):
        """Test complete end-to-end workflow."""
        # Create sample data
        loader = FinancialDataLoader("data")
        news_df = loader._create_sample_news_data()
        
        # Test preprocessing
        preprocessor = FinancialTextPreprocessor()
        features = preprocessor.preprocess_document(news_df.iloc[0]["content"])
        
        assert features["cleaned_text"] is not None
        assert features["word_count"] > 0
        
        # Test feature extraction
        extractor = FinancialFeatureExtractor(max_features=100)
        texts = news_df["content"].tolist()
        X = extractor.extract_all_features(texts, preprocessor)
        
        assert X.shape[0] == len(texts)
        assert X.shape[1] > 0
        
        # Test evaluation
        evaluator = FinancialNLPEvaluator()
        y_true = np.array([0, 1, 2, 0, 1])
        y_pred = np.array([0, 1, 2, 1, 1])
        
        metrics = evaluator.evaluate_classification(y_true, y_pred)
        assert metrics["accuracy"] >= 0


# Fixtures for pytest
@pytest.fixture
def sample_text():
    """Sample text for testing."""
    return "Apple Inc. reported $123 billion in revenue, up 5% from last year."


@pytest.fixture
def sample_queries():
    """Sample queries for testing."""
    return [
        "Hello, how are you?",
        "What's my account balance?",
        "I need investment advice",
        "How is the market sentiment?"
    ]


@pytest.fixture
def sample_labels():
    """Sample labels for testing."""
    return [IntentType.GREETING, IntentType.ACCOUNT_BALANCE, 
            IntentType.INVESTMENT_ADVICE, IntentType.MARKET_SENTIMENT]


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])
