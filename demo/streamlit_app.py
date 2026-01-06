"""
Streamlit demo application for the Financial Chatbot.

This interactive demo showcases the financial chatbot capabilities including
sentiment analysis, intent classification, and document processing.
"""

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from src.models.chatbot import FinancialChatbot, IntentType
from src.data.preprocessing import FinancialTextPreprocessor, FinancialDataLoader
from src.utils.evaluation import FinancialNLPEvaluator, create_sample_evaluation_data

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Financial Chatbot Demo",
    page_icon="💰",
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
    .disclaimer {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
        color: #856404;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 5px;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    .user-message {
        background-color: #e3f2fd;
        margin-left: 20%;
    }
    .bot-message {
        background-color: #f3e5f5;
        margin-right: 20%;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'chatbot' not in st.session_state:
    st.session_state.chatbot = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'preprocessor' not in st.session_state:
    st.session_state.preprocessor = None
if 'data_loader' not in st.session_state:
    st.session_state.data_loader = None


@st.cache_resource
def load_chatbot(model_name: str = "ProsusAI/finbert") -> FinancialChatbot:
    """Load and cache the financial chatbot."""
    try:
        chatbot = FinancialChatbot(model_name)
        return chatbot
    except Exception as e:
        st.error(f"Error loading chatbot: {e}")
        return None


@st.cache_data
def load_sample_data() -> Dict[str, pd.DataFrame]:
    """Load sample financial data."""
    try:
        data_loader = FinancialDataLoader("data")
        news_df = data_loader.load_financial_news()
        chat_df = data_loader.load_chat_interactions()
        return {"news": news_df, "chat": chat_df}
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return {"news": pd.DataFrame(), "chat": pd.DataFrame()}


def display_disclaimer() -> None:
    """Display research disclaimer."""
    st.markdown("""
    <div class="disclaimer">
        <h4>⚠️ Research & Education Disclaimer</h4>
        <p><strong>This is for research and educational purposes only.</strong></p>
        <ul>
            <li>Not intended as investment advice</li>
            <li>Results may be inaccurate or outdated</li>
            <li>Backtests are hypothetical and not indicative of future performance</li>
            <li>Always consult with qualified financial professionals</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)


def chat_interface() -> None:
    """Main chat interface."""
    st.markdown('<h1 class="main-header">💰 Financial Chatbot Demo</h1>', unsafe_allow_html=True)
    display_disclaimer()
    
    # Initialize chatbot
    if st.session_state.chatbot is None:
        with st.spinner("Loading financial chatbot..."):
            st.session_state.chatbot = load_chatbot()
    
    if st.session_state.chatbot is None:
        st.error("Failed to load chatbot. Please check the logs.")
        return
    
    # Chat input
    col1, col2 = st.columns([4, 1])
    
    with col1:
        user_input = st.text_input(
            "Ask me about financial topics:",
            placeholder="e.g., 'What's the market sentiment today?' or 'I need investment advice'",
            key="chat_input"
        )
    
    with col2:
        send_button = st.button("Send", type="primary")
    
    # Process input
    if send_button and user_input:
        with st.spinner("Processing your query..."):
            response = st.session_state.chatbot.process_query(user_input)
            
            # Add to chat history
            st.session_state.chat_history.append({
                "user": user_input,
                "bot": response.text,
                "intent": response.intent.value,
                "confidence": response.confidence,
                "sentiment": response.sentiment,
                "entities": response.entities
            })
    
    # Display chat history
    if st.session_state.chat_history:
        st.markdown("### 💬 Conversation History")
        
        for i, chat in enumerate(reversed(st.session_state.chat_history[-10:])):  # Show last 10
            # User message
            st.markdown(f"""
            <div class="chat-message user-message">
                <strong>You:</strong> {chat["user"]}
            </div>
            """, unsafe_allow_html=True)
            
            # Bot response
            st.markdown(f"""
            <div class="chat-message bot-message">
                <strong>Bot:</strong> {chat["bot"]}
            </div>
            """, unsafe_allow_html=True)
            
            # Response details
            with st.expander(f"Response Details #{len(st.session_state.chat_history) - i}"):
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Intent", chat["intent"])
                with col2:
                    st.metric("Confidence", f"{chat['confidence']:.2f}")
                with col3:
                    st.metric("Sentiment", chat["sentiment"] or "N/A")
                
                if chat["entities"]:
                    st.write("**Extracted Entities:**")
                    for entity in chat["entities"]:
                        st.write(f"- {entity}")
    
    # Clear chat button
    if st.button("Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()


def sentiment_analysis_demo() -> None:
    """Sentiment analysis demonstration."""
    st.markdown("### 📊 Financial Sentiment Analysis")
    
    # Text input for sentiment analysis
    text_input = st.text_area(
        "Enter financial text for sentiment analysis:",
        value="The stock market showed strong gains today following positive earnings reports. Investors are optimistic about the economic outlook.",
        height=100
    )
    
    if st.button("Analyze Sentiment"):
        if st.session_state.chatbot:
            with st.spinner("Analyzing sentiment..."):
                response = st.session_state.chatbot.process_query(text_input)
                
                # Display results
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Sentiment", response.sentiment or "N/A")
                with col2:
                    st.metric("Confidence", f"{response.confidence:.2f}")
                with col3:
                    st.metric("Intent", response.intent.value)
                
                # Show extracted entities
                if response.entities:
                    st.write("**Extracted Financial Entities:**")
                    for entity in response.entities:
                        st.write(f"- {entity}")
        else:
            st.error("Chatbot not loaded. Please go to the Chat tab first.")


def data_exploration() -> None:
    """Data exploration interface."""
    st.markdown("### 📈 Financial Data Exploration")
    
    # Load sample data
    data = load_sample_data()
    
    if data["news"].empty and data["chat"].empty:
        st.warning("No data available. Please ensure data files exist.")
        return
    
    # Data selection
    data_type = st.selectbox("Select Data Type", ["Financial News", "Chat Interactions"])
    
    if data_type == "Financial News" and not data["news"].empty:
        df = data["news"]
        
        # Display basic info
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Articles", len(df))
        with col2:
            st.metric("Unique Sources", df["source"].nunique())
        with col3:
            st.metric("Sentiment Distribution", df["sentiment"].value_counts().to_dict())
        
        # Sentiment distribution chart
        sentiment_counts = df["sentiment"].value_counts()
        fig = px.pie(
            values=sentiment_counts.values,
            names=sentiment_counts.index,
            title="Sentiment Distribution in Financial News"
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Display sample articles
        st.write("**Sample Articles:**")
        for idx, row in df.head(3).iterrows():
            with st.expander(f"{row['headline']} - {row['sentiment']}"):
                st.write(f"**Source:** {row['source']}")
                st.write(f"**Date:** {row['date']}")
                st.write(f"**Content:** {row['content']}")
    
    elif data_type == "Chat Interactions" and not data["chat"].empty:
        df = data["chat"]
        
        # Display basic info
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Interactions", len(df))
        with col2:
            st.metric("Unique Intents", df["intent"].nunique())
        with col3:
            st.metric("Sentiment Distribution", df["sentiment"].value_counts().to_dict())
        
        # Intent distribution chart
        intent_counts = df["intent"].value_counts()
        fig = px.bar(
            x=intent_counts.index,
            y=intent_counts.values,
            title="Intent Distribution in Chat Interactions"
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Display sample interactions
        st.write("**Sample Interactions:**")
        for idx, row in df.head(3).iterrows():
            with st.expander(f"Intent: {row['intent']}"):
                st.write(f"**Query:** {row['query']}")
                st.write(f"**Response:** {row['response']}")
                st.write(f"**Sentiment:** {row['sentiment']}")


def model_evaluation() -> None:
    """Model evaluation interface."""
    st.markdown("### 🔬 Model Evaluation")
    
    if st.button("Run Model Evaluation"):
        with st.spinner("Running evaluation..."):
            # Create sample evaluation data
            X, y_true, y_prob = create_sample_evaluation_data()
            
            # Create sample predictions
            import numpy as np
            np.random.seed(42)
            y_pred = np.random.choice([0, 1, 2], len(y_true), p=[0.3, 0.4, 0.3])
            
            # Initialize evaluator
            evaluator = FinancialNLPEvaluator()
            
            # Evaluate sentiment analysis
            labels = ["negative", "neutral", "positive"]
            results = evaluator.generate_evaluation_report(
                y_true, y_pred, y_prob, labels, "sentiment"
            )
            
            # Display results
            st.markdown("#### 📊 Evaluation Results")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Accuracy", f"{results['accuracy']:.3f}")
            with col2:
                st.metric("Macro F1", f"{results['macro_f1']:.3f}")
            with col3:
                st.metric("Weighted F1", f"{results['weighted_f1']:.3f}")
            with col4:
                if results['roc_auc'] is not None:
                    st.metric("ROC AUC", f"{results['roc_auc']:.3f}")
                else:
                    st.metric("ROC AUC", "N/A")
            
            # Per-class metrics
            st.markdown("#### 📈 Per-Class Metrics")
            
            metrics_df = pd.DataFrame({
                "Class": labels,
                "Precision": results['precision'],
                "Recall": results['recall'],
                "F1-Score": results['f1'],
                "Support": results['support']
            })
            
            st.dataframe(metrics_df, use_container_width=True)
            
            # Confusion matrix visualization
            st.markdown("#### 🎯 Confusion Matrix")
            
            cm = results['confusion_matrix']
            fig = px.imshow(
                cm,
                text_auto=True,
                aspect="auto",
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=labels,
                y=labels,
                title="Confusion Matrix"
            )
            st.plotly_chart(fig, use_container_width=True)


def main() -> None:
    """Main application."""
    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page",
        ["💬 Chat", "📊 Sentiment Analysis", "📈 Data Exploration", "🔬 Model Evaluation"]
    )
    
    # Sidebar info
    st.sidebar.markdown("---")
    st.sidebar.markdown("### About")
    st.sidebar.markdown("""
    This is a research demo of a financial chatbot system that includes:
    - Intent classification
    - Sentiment analysis
    - Entity extraction
    - Document processing
    """)
    
    st.sidebar.markdown("### Features")
    st.sidebar.markdown("""
    - **Intent Classification**: Identifies user intent
    - **Sentiment Analysis**: Analyzes financial sentiment
    - **Entity Extraction**: Finds financial entities
    - **Model Evaluation**: Comprehensive metrics
    """)
    
    # Route to appropriate page
    if page == "💬 Chat":
        chat_interface()
    elif page == "📊 Sentiment Analysis":
        sentiment_analysis_demo()
    elif page == "📈 Data Exploration":
        data_exploration()
    elif page == "🔬 Model Evaluation":
        model_evaluation()


if __name__ == "__main__":
    main()
