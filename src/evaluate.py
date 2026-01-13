import mlflow
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score, accuracy_score, precision_score, recall_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def evaluate_model(model: RandomForestClassifier, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Évaluation complète du modèle avec métriques détaillées"""
    
    # Prédictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Métriques principales
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred, average='weighted'),
        'precision': precision_score(y_test, y_pred, average='weighted'),
        'recall': recall_score(y_test, y_pred, average='weighted'),
        'roc_auc': roc_auc_score(y_test, y_pred_proba)
    }
    
    # Matrice de confusion
    cm = confusion_matrix(y_test, y_pred)
    
    # Rapport de classification
    report = classification_report(y_test, y_pred, output_dict=True)
    
    logger.info("\n" + "="*60)
    logger.info("RAPPORT D'ÉVALUATION DU MODÈLE")
    logger.info("="*60)
    for metric_name, metric_value in metrics.items():
        logger.info(f"{metric_name}: {metric_value:.4f}")
    logger.info(f"Matrice de confusion:\n{cm}")
    logger.info("="*60 + "\n")
    
    return {
        'metrics': metrics,
        'confusion_matrix': cm,
        'classification_report': report,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }

def log_evaluation_to_mlflow(evaluation_result: dict, metrics_prefix: str = ""):
    """Logger les résultats d'évaluation dans MLflow"""
    metrics = evaluation_result['metrics']
    
    for metric_name, metric_value in metrics.items():
        mlflow.log_metric(f"{metrics_prefix}{metric_name}", metric_value)
    
    # Log confusion matrix as artifact
    cm = evaluation_result['confusion_matrix']
    cm_text = f"Confusion Matrix:\n{cm}"
    
    with open('confusion_matrix.txt', 'w') as f:
        f.write(cm_text)
    mlflow.log_artifact('confusion_matrix.txt')

if __name__ == "__main__":
    logger.info("Module d'évaluation prêt à être utilisé")

