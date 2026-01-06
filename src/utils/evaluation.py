"""
Evaluation metrics and performance analysis for financial NLP models.

This module provides comprehensive evaluation metrics for financial
sentiment analysis, intent classification, and document processing tasks.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score
)
from sklearn.model_selection import cross_val_score, StratifiedKFold
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)


class FinancialNLPEvaluator:
    """Comprehensive evaluator for financial NLP models."""
    
    def __init__(self) -> None:
        """Initialize the evaluator."""
        self.results = {}
    
    def evaluate_classification(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None,
        labels: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Evaluate classification performance.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_prob: Prediction probabilities (optional)
            labels: Label names (optional)
            
        Returns:
            Dictionary with evaluation metrics
        """
        metrics = {}
        
        # Basic metrics
        metrics["accuracy"] = accuracy_score(y_true, y_pred)
        
        # Precision, recall, F1
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average=None, zero_division=0
        )
        
        metrics["precision"] = precision
        metrics["recall"] = recall
        metrics["f1"] = f1
        metrics["support"] = support
        
        # Macro and weighted averages
        metrics["macro_precision"] = np.mean(precision)
        metrics["macro_recall"] = np.mean(recall)
        metrics["macro_f1"] = np.mean(f1)
        
        metrics["weighted_precision"] = np.average(precision, weights=support)
        metrics["weighted_recall"] = np.average(recall, weights=support)
        metrics["weighted_f1"] = np.average(f1, weights=support)
        
        # Confusion matrix
        metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred)
        
        # ROC AUC (if probabilities provided)
        if y_prob is not None:
            try:
                if len(np.unique(y_true)) == 2:  # Binary classification
                    metrics["roc_auc"] = roc_auc_score(y_true, y_prob[:, 1])
                else:  # Multiclass
                    metrics["roc_auc"] = roc_auc_score(
                        y_true, y_prob, multi_class='ovr', average='macro'
                    )
            except Exception as e:
                logger.warning(f"Could not calculate ROC AUC: {e}")
                metrics["roc_auc"] = None
        
        # Classification report
        if labels is not None:
            metrics["classification_report"] = classification_report(
                y_true, y_pred, target_names=labels, output_dict=True, zero_division=0
            )
        
        return metrics
    
    def evaluate_sentiment_analysis(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Evaluate sentiment analysis performance.
        
        Args:
            y_true: True sentiment labels
            y_pred: Predicted sentiment labels
            y_prob: Prediction probabilities (optional)
            
        Returns:
            Dictionary with sentiment-specific metrics
        """
        metrics = self.evaluate_classification(y_true, y_pred, y_prob)
        
        # Sentiment-specific metrics
        sentiment_labels = ["negative", "neutral", "positive"]
        
        # Calculate per-sentiment metrics
        sentiment_metrics = {}
        for i, label in enumerate(sentiment_labels):
            if i < len(metrics["precision"]):
                sentiment_metrics[f"{label}_precision"] = metrics["precision"][i]
                sentiment_metrics[f"{label}_recall"] = metrics["recall"][i]
                sentiment_metrics[f"{label}_f1"] = metrics["f1"][i]
                sentiment_metrics[f"{label}_support"] = metrics["support"][i]
        
        metrics.update(sentiment_metrics)
        
        # Sentiment accuracy (correctly classified sentiment)
        metrics["sentiment_accuracy"] = metrics["accuracy"]
        
        return metrics
    
    def evaluate_intent_classification(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None,
        intent_labels: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Evaluate intent classification performance.
        
        Args:
            y_true: True intent labels
            y_pred: Predicted intent labels
            y_prob: Prediction probabilities (optional)
            intent_labels: Intent label names (optional)
            
        Returns:
            Dictionary with intent-specific metrics
        """
        metrics = self.evaluate_classification(y_true, y_pred, y_prob, intent_labels)
        
        # Intent-specific metrics
        if intent_labels is not None:
            intent_metrics = {}
            for i, label in enumerate(intent_labels):
                if i < len(metrics["precision"]):
                    intent_metrics[f"{label}_precision"] = metrics["precision"][i]
                    intent_metrics[f"{label}_recall"] = metrics["recall"][i]
                    intent_metrics[f"{label}_f1"] = metrics["f1"][i]
                    intent_metrics[f"{label}_support"] = metrics["support"][i]
            
            metrics.update(intent_metrics)
        
        # Intent accuracy
        metrics["intent_accuracy"] = metrics["accuracy"]
        
        return metrics
    
    def cross_validate_model(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        cv_folds: int = 5,
        scoring: str = "accuracy"
    ) -> Dict[str, Any]:
        """
        Perform cross-validation on a model.
        
        Args:
            model: Model to evaluate
            X: Feature matrix
            y: Target labels
            cv_folds: Number of CV folds
            scoring: Scoring metric
            
        Returns:
            Dictionary with CV results
        """
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        
        cv_scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)
        
        return {
            "cv_scores": cv_scores,
            "cv_mean": np.mean(cv_scores),
            "cv_std": np.std(cv_scores),
            "cv_min": np.min(cv_scores),
            "cv_max": np.max(cv_scores)
        }
    
    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        labels: Optional[List[str]] = None,
        title: str = "Confusion Matrix",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            labels: Label names
            title: Plot title
            save_path: Path to save plot
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=labels,
            yticklabels=labels
        )
        plt.title(title)
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_roc_curve(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        title: str = "ROC Curve",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot ROC curve.
        
        Args:
            y_true: True labels
            y_prob: Prediction probabilities
            title: Plot title
            save_path: Path to save plot
        """
        if len(np.unique(y_true)) == 2:  # Binary classification
            fpr, tpr, _ = roc_curve(y_true, y_prob[:, 1])
            auc_score = roc_auc_score(y_true, y_prob[:, 1])
            
            plt.figure(figsize=(8, 6))
            plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_score:.3f})')
            plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(title)
            plt.legend()
            plt.grid(True)
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.show()
    
    def plot_precision_recall_curve(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        title: str = "Precision-Recall Curve",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot precision-recall curve.
        
        Args:
            y_true: True labels
            y_prob: Prediction probabilities
            title: Plot title
            save_path: Path to save plot
        """
        if len(np.unique(y_true)) == 2:  # Binary classification
            precision, recall, _ = precision_recall_curve(y_true, y_prob[:, 1])
            ap_score = average_precision_score(y_true, y_prob[:, 1])
            
            plt.figure(figsize=(8, 6))
            plt.plot(recall, precision, label=f'PR Curve (AP = {ap_score:.3f})')
            plt.xlabel('Recall')
            plt.ylabel('Precision')
            plt.title(title)
            plt.legend()
            plt.grid(True)
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.show()
    
    def generate_evaluation_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None,
        labels: Optional[List[str]] = None,
        task_type: str = "classification"
    ) -> Dict[str, Any]:
        """
        Generate comprehensive evaluation report.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_prob: Prediction probabilities
            labels: Label names
            task_type: Type of task (classification, sentiment, intent)
            
        Returns:
            Comprehensive evaluation report
        """
        if task_type == "sentiment":
            metrics = self.evaluate_sentiment_analysis(y_true, y_pred, y_prob)
        elif task_type == "intent":
            metrics = self.evaluate_intent_classification(y_true, y_pred, y_prob, labels)
        else:
            metrics = self.evaluate_classification(y_true, y_pred, y_prob, labels)
        
        # Add summary statistics
        metrics["summary"] = {
            "total_samples": len(y_true),
            "unique_classes": len(np.unique(y_true)),
            "class_distribution": dict(zip(*np.unique(y_true, return_counts=True))),
            "best_performing_class": labels[np.argmax(metrics["f1"])] if labels else None,
            "worst_performing_class": labels[np.argmin(metrics["f1"])] if labels else None
        }
        
        return metrics
    
    def save_evaluation_results(
        self,
        results: Dict[str, Any],
        file_path: str
    ) -> None:
        """
        Save evaluation results to file.
        
        Args:
            results: Evaluation results dictionary
            file_path: Path to save results
        """
        # Convert numpy arrays to lists for JSON serialization
        serializable_results = {}
        for key, value in results.items():
            if isinstance(value, np.ndarray):
                serializable_results[key] = value.tolist()
            elif isinstance(value, np.integer):
                serializable_results[key] = int(value)
            elif isinstance(value, np.floating):
                serializable_results[key] = float(value)
            else:
                serializable_results[key] = value
        
        # Save as JSON
        import json
        with open(file_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        logger.info(f"Evaluation results saved to {file_path}")


class FinancialModelComparator:
    """Compare multiple financial NLP models."""
    
    def __init__(self) -> None:
        """Initialize the model comparator."""
        self.models = {}
        self.results = {}
    
    def add_model(self, name: str, model: Any) -> None:
        """
        Add a model for comparison.
        
        Args:
            name: Model name
            model: Model instance
        """
        self.models[name] = model
    
    def compare_models(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        labels: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Compare all models on test data.
        
        Args:
            X_test: Test features
            y_test: Test labels
            labels: Label names
            
        Returns:
            DataFrame with comparison results
        """
        evaluator = FinancialNLPEvaluator()
        comparison_results = []
        
        for name, model in self.models.items():
            try:
                # Make predictions
                y_pred = model.predict(X_test)
                
                # Get probabilities if available
                y_prob = None
                if hasattr(model, 'predict_proba'):
                    y_prob = model.predict_proba(X_test)
                
                # Evaluate model
                metrics = evaluator.evaluate_classification(y_test, y_pred, y_prob, labels)
                
                # Store results
                result = {
                    "model": name,
                    "accuracy": metrics["accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "weighted_f1": metrics["weighted_f1"],
                    "macro_precision": metrics["macro_precision"],
                    "macro_recall": metrics["macro_recall"]
                }
                
                if metrics["roc_auc"] is not None:
                    result["roc_auc"] = metrics["roc_auc"]
                
                comparison_results.append(result)
                self.results[name] = metrics
                
            except Exception as e:
                logger.error(f"Error evaluating model {name}: {e}")
                comparison_results.append({
                    "model": name,
                    "accuracy": 0.0,
                    "macro_f1": 0.0,
                    "weighted_f1": 0.0,
                    "macro_precision": 0.0,
                    "macro_recall": 0.0,
                    "error": str(e)
                })
        
        return pd.DataFrame(comparison_results)
    
    def plot_model_comparison(
        self,
        comparison_df: pd.DataFrame,
        metric: str = "accuracy",
        title: str = "Model Comparison",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot model comparison results.
        
        Args:
            comparison_df: Comparison results DataFrame
            metric: Metric to plot
            title: Plot title
            save_path: Path to save plot
        """
        plt.figure(figsize=(10, 6))
        bars = plt.bar(comparison_df["model"], comparison_df[metric])
        plt.title(title)
        plt.xlabel("Model")
        plt.ylabel(metric.replace("_", " ").title())
        plt.xticks(rotation=45)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()


def create_sample_evaluation_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create sample data for evaluation demonstration.
    
    Returns:
        Tuple of (X, y_true, y_prob) for testing
    """
    np.random.seed(42)
    
    # Create sample features (TF-IDF-like features)
    n_samples = 1000
    n_features = 100
    X = np.random.randn(n_samples, n_features)
    
    # Create sample labels (sentiment: 0=negative, 1=neutral, 2=positive)
    y_true = np.random.choice([0, 1, 2], n_samples, p=[0.3, 0.4, 0.3])
    
    # Create sample probabilities
    y_prob = np.random.rand(n_samples, 3)
    y_prob = y_prob / y_prob.sum(axis=1, keepdims=True)
    
    return X, y_true, y_prob


if __name__ == "__main__":
    # Create sample data
    X, y_true, y_prob = create_sample_evaluation_data()
    
    # Create sample predictions
    np.random.seed(42)
    y_pred = np.random.choice([0, 1, 2], len(y_true), p=[0.3, 0.4, 0.3])
    
    # Initialize evaluator
    evaluator = FinancialNLPEvaluator()
    
    # Evaluate sentiment analysis
    labels = ["negative", "neutral", "positive"]
    results = evaluator.generate_evaluation_report(
        y_true, y_pred, y_prob, labels, "sentiment"
    )
    
    print("Sentiment Analysis Evaluation Results:")
    print(f"Accuracy: {results['accuracy']:.3f}")
    print(f"Macro F1: {results['macro_f1']:.3f}")
    print(f"Weighted F1: {results['weighted_f1']:.3f}")
    
    if results['roc_auc'] is not None:
        print(f"ROC AUC: {results['roc_auc']:.3f}")
    
    print("\nPer-class metrics:")
    for i, label in enumerate(labels):
        if i < len(results['precision']):
            print(f"{label}: P={results['precision'][i]:.3f}, "
                  f"R={results['recall'][i]:.3f}, "
                  f"F1={results['f1'][i]:.3f}")
    
    # Save results
    evaluator.save_evaluation_results(results, "assets/evaluation_results.json")
