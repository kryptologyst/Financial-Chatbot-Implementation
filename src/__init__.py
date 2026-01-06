"""
Financial Chatbot Implementation

A modern financial chatbot system for research and education purposes.
"""

__version__ = "0.1.0"
__author__ = "Research Team"
__email__ = "research@example.com"

from .models.chatbot import FinancialChatbot, IntentType, ChatResponse
from .data.preprocessing import FinancialTextPreprocessor, FinancialFeatureExtractor, FinancialDataLoader
from .utils.evaluation import FinancialNLPEvaluator, FinancialModelComparator

__all__ = [
    "FinancialChatbot",
    "IntentType", 
    "ChatResponse",
    "FinancialTextPreprocessor",
    "FinancialFeatureExtractor",
    "FinancialDataLoader",
    "FinancialNLPEvaluator",
    "FinancialModelComparator"
]
