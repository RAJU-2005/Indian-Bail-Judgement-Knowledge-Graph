"""
Evaluation Metrics, Scorecards & Benchmark Diagnostics (Stage 7)
Provides precision, recall, F1 calculation, latency measurement,
master scorecard assembly, and error taxonomy classification.
"""

from typing import Dict, List, Optional, Tuple, Any, Union
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix


def compute_ner_metrics(
    y_true: List[str],
    y_pred: List[str],
    labels: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Computes strict Precision, Recall, and F1-score across token/mention labels.
    """
    p, r, f1, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    p_w, r_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    
    return {
        "precision_macro": float(p),
        "recall_macro": float(r),
        "f1_macro": float(f1),
        "precision_weighted": float(p_w),
        "recall_weighted": float(r_w),
        "f1_weighted": float(f1_w)
    }


def compute_binary_metrics(
    y_true: List[Union[int, bool, str]],
    y_pred: List[Union[int, bool, str]],
    pos_label: Any = 1
) -> Dict[str, float]:
    """
    Computes Precision, Recall, and F1 for a binary outcome task (e.g. Granted vs Rejected).
    """
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, pos_label=pos_label, average="binary", zero_division=0
    )
    return {
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1)
    }


def compute_confusion_matrix_df(
    y_true: List[str],
    y_pred: List[str],
    labels: List[str]
) -> pd.DataFrame:
    """Returns a labeled pandas DataFrame confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return pd.DataFrame(cm, index=[f"True_{l}" for l in labels], columns=[f"Pred_{l}" for l in labels])


def generate_master_scorecard(stage_metrics: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Compiles individual stage evaluations into a consolidated master scorecard DataFrame.
    
    Expected format per stage entry:
    {
        "Pipeline Stage": "Stage 3: Legal NER",
        "Target Task": "14-Class Entity Mention Extraction",
        "Precision": 0.963,
        "Recall": 0.942,
        "F1-Score": 0.952,
        "Latency (s)": 42.10,
        "Throughput (units/s)": "3,882 sents/s",
        "Benchmark / Ground Truth": "Gold Standard 17 Annotations"
    }
    """
    return pd.DataFrame(stage_metrics)
