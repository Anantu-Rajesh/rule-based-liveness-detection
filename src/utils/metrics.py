"""
Evaluation metrics for anti-spoofing
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    roc_auc_score, roc_curve, confusion_matrix,
    classification_report
)
from typing import Dict, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns


def calculate_metrics(y_true: np.ndarray, 
                     y_pred: np.ndarray,
                     y_scores: Optional[np.ndarray] = None) -> Dict:
    """
    Calculate comprehensive evaluation metrics
    
    Args:
        y_true: Ground truth labels (0=spoof, 1=live)
        y_pred: Predicted labels
        y_scores: Prediction scores/probabilities
        
    Returns:
        Dictionary of metrics
    """
    # Basic metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='binary'
    )
    
    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    # Calculate APCER and BPCER (anti-spoofing specific metrics)
    # APCER: Attack Presentation Classification Error Rate
    # BPCER: Bona Fide Presentation Classification Error Rate
    apcer = fp / (tn + fp) if (tn + fp) > 0 else 0.0
    bpcer = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    
    # ACER: Average Classification Error Rate
    acer = (apcer + bpcer) / 2
    
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'true_positive': int(tp),
        'true_negative': int(tn),
        'false_positive': int(fp),
        'false_negative': int(fn),
        'apcer': apcer,  # False acceptance rate for attacks
        'bpcer': bpcer,  # False rejection rate for genuine
        'acer': acer,    # Overall error rate
    }
    
    # AUC if scores provided
    if y_scores is not None:
        try:
            auc = roc_auc_score(y_true, y_scores)
            metrics['auc'] = auc
        except:
            metrics['auc'] = 0.0
    
    return metrics


def calculate_eer(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """
    Calculate Equal Error Rate (EER)
    Point where FAR = FRR
    
    Args:
        y_true: Ground truth labels
        y_scores: Prediction scores
        
    Returns:
        EER value
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1 - tpr
    
    # Find EER point
    eer_threshold = thresholds[np.nanargmin(np.absolute((fnr - fpr)))]
    eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
    
    return float(eer)


def calculate_hter(y_true: np.ndarray, 
                   y_pred: np.ndarray) -> float:
    """
    Calculate Half Total Error Rate (HTER)
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        
    Returns:
        HTER value
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    far = fp / (tn + fp) if (tn + fp) > 0 else 0.0
    frr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    
    hter = (far + frr) / 2
    
    return hter


def print_evaluation_report(y_true: np.ndarray,
                           y_pred: np.ndarray,
                           y_scores: Optional[np.ndarray] = None,
                           dataset_name: str = "Test Set"):
    """
    Print comprehensive evaluation report
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        y_scores: Prediction scores
        dataset_name: Name of dataset
    """
    print(f"\n{'='*60}")
    print(f"Evaluation Report: {dataset_name}")
    print(f"{'='*60}\n")
    
    # Calculate metrics
    metrics = calculate_metrics(y_true, y_pred, y_scores)
    
    # Print classification report
    print("Classification Report:")
    print(classification_report(y_true, y_pred, 
                               target_names=['Spoof', 'Live']))
    
    # Print anti-spoofing metrics
    print("\nAnti-Spoofing Metrics:")
    print(f"  APCER (Attack Pass Rate):    {metrics['apcer']:.4f}")
    print(f"  BPCER (Genuine Reject Rate): {metrics['bpcer']:.4f}")
    print(f"  ACER (Average Error Rate):   {metrics['acer']:.4f}")
    
    if 'auc' in metrics:
        print(f"  AUC-ROC:                     {metrics['auc']:.4f}")
    
    if y_scores is not None:
        eer = calculate_eer(y_true, y_scores)
        hter = calculate_hter(y_true, y_pred)
        print(f"  EER (Equal Error Rate):      {eer:.4f}")
        print(f"  HTER (Half Total Error):     {hter:.4f}")
    
    # Confusion matrix
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_true, y_pred)
    print("              Predicted")
    print("              Spoof  Live")
    print(f"Actual Spoof  {cm[0,0]:5d}  {cm[0,1]:5d}")
    print(f"       Live   {cm[1,0]:5d}  {cm[1,1]:5d}")
    
    print(f"\n{'='*60}\n")


def plot_confusion_matrix(y_true: np.ndarray,
                         y_pred: np.ndarray,
                         save_path: Optional[str] = None):
    """
    Plot confusion matrix
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        save_path: Path to save plot
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
               xticklabels=['Spoof', 'Live'],
               yticklabels=['Spoof', 'Live'])
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_roc_curve(y_true: np.ndarray,
                  y_scores: np.ndarray,
                  save_path: Optional[str] = None):
    """
    Plot ROC curve
    
    Args:
        y_true: Ground truth labels
        y_scores: Prediction scores
        save_path: Path to save plot
    """
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    auc = roc_auc_score(y_true, y_scores)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f'ROC (AUC = {auc:.4f})')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


class MetricsTracker:
    """Track metrics during training/evaluation"""
    
    def __init__(self):
        """Initialize tracker"""
        self.reset()
    
    def reset(self):
        """Reset all tracked values"""
        self.predictions = []
        self.labels = []
        self.scores = []
    
    def update(self, y_pred: np.ndarray, 
              y_true: np.ndarray,
              y_score: Optional[np.ndarray] = None):
        """
        Update tracker with new predictions
        
        Args:
            y_pred: Predictions
            y_true: Ground truth
            y_score: Prediction scores
        """
        self.predictions.extend(y_pred.tolist())
        self.labels.extend(y_true.tolist())
        if y_score is not None:
            self.scores.extend(y_score.tolist())
    
    def compute(self) -> Dict:
        """Compute metrics from tracked values"""
        y_pred = np.array(self.predictions)
        y_true = np.array(self.labels)
        y_scores = np.array(self.scores) if self.scores else None
        
        return calculate_metrics(y_true, y_pred, y_scores)
