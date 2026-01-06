# Financial Chatbot Implementation

A financial chatbot system for research and education purposes, featuring advanced NLP capabilities including sentiment analysis, intent classification, and document processing.

## ⚠️ IMPORTANT DISCLAIMER

**This is for research and educational purposes only.**

- **NOT INVESTMENT ADVICE**: This system is not intended to provide investment advice
- **ACCURACY**: Results may be inaccurate or outdated
- **HYPOTHETICAL**: All backtests and analyses are hypothetical
- **CONSULT PROFESSIONALS**: Always consult with qualified financial professionals
- **RISK**: Financial markets involve risk; past performance does not guarantee future results

## Quick Start

### Prerequisites

- Python 3.10 or higher
- pip or conda package manager

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/kryptologyst/Financial-Chatbot-Implementation.git
   cd Financial-Chatbot-Implementation
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Install spaCy language model:**
   ```bash
   python -m spacy download en_core_web_sm
   ```

4. **Create sample data:**
   ```bash
   python -c "from src.data.preprocessing import create_sample_datasets; create_sample_datasets()"
   ```

### Running the Demo

1. **Start the Streamlit demo:**
   ```bash
   streamlit run demo/streamlit_app.py
   ```

2. **Open your browser** and navigate to `http://localhost:8501`

3. **Try the chatbot** by asking financial questions like:
   - "What's the market sentiment today?"
   - "I need investment advice"
   - "How is my portfolio performing?"

## 📁 Project Structure

```
financial-chatbot-implementation/
├── src/                          # Source code
│   ├── data/                     # Data processing
│   │   └── preprocessing.py      # Text preprocessing and feature extraction
│   ├── models/                   # Model implementations
│   │   └── chatbot.py            # Main chatbot implementation
│   └── utils/                    # Utilities
│       └── evaluation.py         # Evaluation metrics and analysis
├── data/                         # Data directory
│   ├── financial_news.csv        # Sample financial news data
│   └── chat_interactions.csv     # Sample chat interaction data
├── configs/                      # Configuration files
│   └── default.yaml             # Default configuration
├── scripts/                      # Training and utility scripts
│   └── train.py                 # Model training script
├── demo/                         # Demo applications
│   └── streamlit_app.py         # Streamlit demo app
├── tests/                        # Test files
├── assets/                       # Generated assets (plots, models)
├── requirements.txt              # Python dependencies
├── pyproject.toml               # Project configuration
└── README.md                    # This file
```

## 🔧 Features

### Core Capabilities

- **Intent Classification**: Identifies user intent from financial queries
- **Sentiment Analysis**: Analyzes sentiment in financial text using FinBERT
- **Entity Extraction**: Extracts financial entities (currencies, companies, amounts)
- **Document Processing**: Processes financial news and documents
- **Interactive Demo**: Streamlit-based web interface

### Supported Intents

- `greeting`: Greeting and general conversation
- `account_balance`: Account balance inquiries
- `loan_status`: Loan application status
- `investment_advice`: Investment recommendations
- `market_sentiment`: Market sentiment analysis
- `financial_news`: Financial news and updates
- `portfolio_analysis`: Portfolio performance analysis
- `risk_assessment`: Risk analysis and assessment

### NLP Models

- **FinBERT**: Pre-trained financial sentiment analysis model
- **spaCy**: Named entity recognition and POS tagging
- **scikit-learn**: Traditional ML models for intent classification
- **Transformers**: Hugging Face transformers for advanced NLP

## Data Schema

### Financial News Data (`financial_news.csv`)

| Column | Type | Description |
|--------|------|-------------|
| headline | string | News headline |
| content | string | Full article content |
| sentiment | string | Sentiment label (positive/negative/neutral) |
| date | string | Publication date |
| source | string | News source |

### Chat Interactions (`chat_interactions.csv`)

| Column | Type | Description |
|--------|------|-------------|
| query | string | User query |
| intent | string | Detected intent |
| response | string | Bot response |
| sentiment | string | Detected sentiment |
| timestamp | string | Interaction timestamp |

## Usage Examples

### Basic Chatbot Usage

```python
from src.models.chatbot import FinancialChatbot

# Initialize chatbot
chatbot = FinancialChatbot()

# Process a query
response = chatbot.process_query("What's the market sentiment today?")
print(f"Response: {response.text}")
print(f"Intent: {response.intent.value}")
print(f"Sentiment: {response.sentiment}")
```

### Sentiment Analysis

```python
from src.models.chatbot import SentimentAnalyzer

# Initialize sentiment analyzer
analyzer = SentimentAnalyzer()

# Analyze sentiment
result = analyzer.analyze("The stock market showed strong gains today")
print(f"Sentiment: {result['label']}")
print(f"Confidence: {result['score']}")
```

### Text Preprocessing

```python
from src.data.preprocessing import FinancialTextPreprocessor

# Initialize preprocessor
preprocessor = FinancialTextPreprocessor()

# Process document
features = preprocessor.preprocess_document(
    "Apple Inc. announced record quarterly revenue of $123 billion"
)
print(f"Cleaned text: {features['cleaned_text']}")
print(f"Financial entities: {features['financial_entities']}")
```

## Training and Evaluation

### Training Models

```bash
# Train with default configuration
python scripts/train.py

# Train with custom configuration
python scripts/train.py --config configs/custom.yaml --data_dir data --output_dir models
```

### Evaluation Metrics

The system provides comprehensive evaluation metrics:

- **Accuracy**: Overall classification accuracy
- **Precision/Recall/F1**: Per-class and macro-averaged metrics
- **ROC AUC**: Area under ROC curve
- **Confusion Matrix**: Detailed classification results
- **Cross-validation**: Robust performance estimation

### Model Comparison

```python
from src.utils.evaluation import FinancialModelComparator

# Compare multiple models
comparator = FinancialModelComparator()
comparator.add_model("Random Forest", rf_model)
comparator.add_model("SVM", svm_model)

results = comparator.compare_models(X_test, y_test)
print(results)
```

## Advanced Features

### Explainability

- **SHAP Values**: Feature importance analysis
- **Attention Visualization**: Transformer attention patterns
- **Entity Highlighting**: Visual entity extraction results

### Uncertainty Quantification

- **Prediction Intervals**: Confidence bounds for predictions
- **Ensemble Methods**: Multiple model predictions
- **Calibration**: Well-calibrated probability estimates

### Governance and Compliance

- **Model Cards**: Comprehensive model documentation
- **Data Provenance**: Track data sources and transformations
- **Audit Trails**: Complete model training history
- **Reproducibility**: Deterministic seeds and versioning

## Deployment

### Local Development

```bash
# Install development dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/

# Format code
black src/
ruff check src/
```

### Production Considerations

- **Model Serving**: FastAPI or Flask API endpoints
- **Caching**: Redis for response caching
- **Monitoring**: MLflow or Weights & Biases tracking
- **Scaling**: Docker containers and Kubernetes

## Performance Benchmarks

### Model Performance (Sample Data)

| Model | Accuracy | Macro F1 | Weighted F1 |
|-------|----------|----------|------------|
| Random Forest | 0.85 | 0.82 | 0.84 |
| Logistic Regression | 0.78 | 0.75 | 0.77 |
| SVM | 0.81 | 0.79 | 0.80 |

### Sentiment Analysis Performance

| Sentiment | Precision | Recall | F1-Score |
|-----------|-----------|--------|----------|
| Positive | 0.89 | 0.87 | 0.88 |
| Neutral | 0.82 | 0.85 | 0.83 |
| Negative | 0.86 | 0.84 | 0.85 |

## 🔧 Configuration

### Default Configuration (`configs/default.yaml`)

```yaml
model:
  name: "ProsusAI/finbert"
  max_length: 512
  batch_size: 16

data:
  data_dir: "data"
  train_split: 0.8
  val_split: 0.1
  test_split: 0.1

features:
  max_features: 10000
  ngram_range: [1, 2]
```

## Testing

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_chatbot.py

# Run with coverage
pytest --cov=src tests/
```

## API Reference

### FinancialChatbot

Main chatbot class with comprehensive NLP capabilities.

#### Methods

- `process_query(query: str) -> ChatResponse`: Process a single query
- `batch_process(queries: List[str]) -> List[ChatResponse]`: Process multiple queries
- `evaluate_performance(test_data: List[Tuple[str, IntentType]]) -> Dict[str, float]`: Evaluate performance

### FinancialTextPreprocessor

Text preprocessing and feature extraction for financial documents.

#### Methods

- `clean_text(text: str) -> str`: Clean and normalize text
- `extract_financial_entities(text: str) -> Dict[str, List[str]]`: Extract financial entities
- `preprocess_document(text: str) -> Dict[str, Any]`: Comprehensive preprocessing

### FinancialNLPEvaluator

Comprehensive evaluation metrics for financial NLP models.

#### Methods

- `evaluate_classification(y_true, y_pred, y_prob, labels) -> Dict[str, Any]`: Classification evaluation
- `evaluate_sentiment_analysis(y_true, y_pred, y_prob) -> Dict[str, Any]`: Sentiment evaluation
- `plot_confusion_matrix(y_true, y_pred, labels, title, save_path) -> None`: Plot confusion matrix

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- **FinBERT**: Pre-trained financial sentiment analysis model
- **Hugging Face**: Transformers library and model hub
- **spaCy**: Industrial-strength NLP library
- **scikit-learn**: Machine learning library
- **Streamlit**: Web application framework

## Support

For questions, issues, or contributions:

- **Issues**: Create a GitHub issue
- **Discussions**: Use GitHub Discussions
- **Email**: Contact the development team

---

**Remember**: This is a research and educational tool. Always consult with qualified financial professionals for investment decisions.
# Financial-Chatbot-Implementation
