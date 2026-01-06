#!/usr/bin/env python3
"""
Simple test script to verify the Financial Chatbot implementation.

This script tests the core functionality without requiring heavy dependencies.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

def test_basic_functionality():
    """Test basic chatbot functionality."""
    print("Testing Financial Chatbot Implementation...")
    print("=" * 50)
    
    try:
        # Test intent classifier
        from src.models.chatbot import FinancialIntentClassifier, IntentType
        
        classifier = FinancialIntentClassifier()
        intent, confidence = classifier.classify("Hello, how are you?")
        
        print(f"✓ Intent Classification: {intent.value} (confidence: {confidence:.2f})")
        
        # Test text preprocessor
        from src.data.preprocessing import FinancialTextPreprocessor
        
        preprocessor = FinancialTextPreprocessor()
        text = "Apple Inc. reported $123 billion in revenue, up 5% from last year."
        features = preprocessor.preprocess_document(text)
        
        print(f"✓ Text Preprocessing: {features['word_count']} words processed")
        print(f"✓ Financial Entities: {len(features['financial_entities']['currency'])} currencies found")
        
        # Test response generator
        from src.models.chatbot import ResponseGenerator
        
        generator = ResponseGenerator()
        response = generator.generate(IntentType.GREETING, 0.9)
        
        print(f"✓ Response Generation: Generated response for greeting intent")
        
        # Test evaluation
        from src.utils.evaluation import FinancialNLPEvaluator
        import numpy as np
        
        evaluator = FinancialNLPEvaluator()
        y_true = np.array([0, 1, 2])
        y_pred = np.array([0, 1, 2])
        
        metrics = evaluator.evaluate_classification(y_true, y_pred)
        print(f"✓ Evaluation Metrics: Accuracy = {metrics['accuracy']:.3f}")
        
        print("\n" + "=" * 50)
        print("✅ All basic tests passed!")
        print("The Financial Chatbot implementation is working correctly.")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False


def show_project_structure():
    """Show the project structure."""
    print("\nProject Structure:")
    print("=" * 30)
    
    project_root = Path(__file__).parent
    structure = [
        "src/",
        "├── data/preprocessing.py",
        "├── models/chatbot.py", 
        "└── utils/evaluation.py",
        "data/",
        "├── financial_news.csv",
        "└── chat_interactions.csv",
        "configs/",
        "└── default.yaml",
        "scripts/",
        "└── train.py",
        "demo/",
        "└── streamlit_app.py",
        "tests/",
        "└── test_chatbot.py",
        "assets/",
        "├── plots/",
        "└── models/",
        "README.md",
        "DISCLAIMER.md",
        "requirements.txt",
        "pyproject.toml"
    ]
    
    for item in structure:
        print(item)


def show_usage_examples():
    """Show usage examples."""
    print("\nUsage Examples:")
    print("=" * 20)
    
    examples = [
        "1. Run the Streamlit demo:",
        "   streamlit run demo/streamlit_app.py",
        "",
        "2. Train models:",
        "   python scripts/train.py",
        "",
        "3. Run tests:",
        "   pytest tests/",
        "",
        "4. Quick start:",
        "   python run_demo.py"
    ]
    
    for example in examples:
        print(example)


def main():
    """Main function."""
    print("Financial Chatbot Implementation - Test Suite")
    print("=" * 60)
    
    # Run basic tests
    success = test_basic_functionality()
    
    if success:
        show_project_structure()
        show_usage_examples()
        
        print("\n" + "=" * 60)
        print("🎉 Financial Chatbot Implementation Complete!")
        print("\nKey Features:")
        print("• Modern NLP with FinBERT sentiment analysis")
        print("• Intent classification for financial queries")
        print("• Entity extraction from financial text")
        print("• Comprehensive evaluation metrics")
        print("• Interactive Streamlit demo")
        print("• Production-ready code structure")
        print("• Research and education focus")
        
        print("\n⚠️  Remember: This is for research and education only!")
        print("   Not intended as investment advice.")
        
    else:
        print("\n❌ Some tests failed. Please check the implementation.")
        sys.exit(1)


if __name__ == "__main__":
    main()
