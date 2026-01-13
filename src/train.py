import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
import pandas as pd
from typing import Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Meilleurs paramètres trouvés par Optuna
BEST_PARAMS = {
    'n_estimators': 267,
    'max_depth': 7,
    'min_samples_split': 5,
    'min_samples_leaf': 1,
    'max_features': 'log2',
    'bootstrap': False
}

def load_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Charger les données d'entraînement et test"""
    train_df = pd.read_csv('data/train.csv')
    test_df = pd.read_csv('data/test.csv')
    return train_df, test_df

def train(train_df: pd.DataFrame) -> RandomForestClassifier:
    """Entraîner le modèle avec les meilleurs paramètres"""
    X = train_df.drop('target', axis=1)
    y = train_df['target']
    model = RandomForestClassifier(**BEST_PARAMS, random_state=42, n_jobs=-1)
    logger.info(f"Entraînement avec paramètres: {BEST_PARAMS}")
    model.fit(X, y)
    return model

def evaluate(model: RandomForestClassifier, test_df: pd.DataFrame) -> dict:
    """Évaluer le modèle sur l'ensemble test"""
    X_test = test_df.drop('target', axis=1)
    y_test = test_df['target']
    preds = model.predict(X_test)
    
    metrics = {
        'f1_score': f1_score(y_test, preds, average='weighted'),
        'accuracy': accuracy_score(y_test, preds),
        'precision': precision_score(y_test, preds, average='weighted'),
        'recall': recall_score(y_test, preds, average='weighted')
    }
    
    logger.info(f"Métriques de test: {metrics}")
    return metrics

def export_model(model: RandomForestClassifier):
    """Exporter le modèle avec MLflow"""
    mlflow.sklearn.log_model(model, 'best_model')
    logger.info("Modèle exporté dans MLflow")

def ml_pipeline():
    """Pipeline ML complet"""
    logger.info("\n" + "="*60)
    logger.info("Démarrage du pipeline ML")
    logger.info("="*60)
    
    # Configuration MLflow
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("production-pipeline")
    
    with mlflow.start_run() as run:
        # 1. Chargement des données
        logger.info("1. Chargement des données...")
        train_df, test_df = load_data()
        mlflow.log_param("train_size", len(train_df))
        mlflow.log_param("test_size", len(test_df))
        
        # 2. Entraînement
        logger.info("2. Entraînement du modèle...")
        model = train(train_df)
        mlflow.log_params(BEST_PARAMS)
        
        # 3. Évaluation
        logger.info("3. Évaluation du modèle...")
        metrics = evaluate(model, test_df)
        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, metric_value)
        
        # 4. Export dans MLflow
        logger.info("4. Export du modèle dans MLflow...")
        export_model(model)
        
        # 5. Sauvegarde locale pour l'inférence ✨ NOUVEAU
        logger.info("5. Sauvegarde locale du modèle...")
        mlflow.sklearn.save_model(model, "model_export")
        logger.info("✓ Modèle sauvegardé dans ./model_export")
        
        logger.info("\n" + "="*60)
        logger.info("Pipeline terminé avec succès!")
        logger.info("="*60 + "\n")

if __name__ == "__main__":
    ml_pipeline()