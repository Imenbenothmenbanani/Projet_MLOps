import optuna
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from sklearn.model_selection import cross_val_score
import pandas as pd
import logging
import os
import shutil
import warnings
from optuna.integration.mlflow import MLflowCallback

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def objective(trial):
    """Fonction objectif pour l'optimisation Optuna"""
    try:
        # Chargement des données
        train_df = pd.read_csv('data/train.csv')
        X = train_df.drop('target', axis=1)
        y = train_df['target']
        
        # Hyperparamètres à optimiser
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 300),
            'max_depth': trial.suggest_int('max_depth', 3, 15),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 10),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 5),
            'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2']),
            'bootstrap': trial.suggest_categorical('bootstrap', [True, False]),
        }
        
        # Entraînement et évaluation (Cross-Validation)
        model = RandomForestClassifier(**params, random_state=42, n_jobs=-1)
        cv_scores = cross_val_score(model, X, y, cv=5, scoring='f1_weighted')
        score = cv_scores.mean()
        
        # Log des paramètres dans MLflow
        with mlflow.start_run(nested=True):
            mlflow.log_params(params)
            mlflow.log_metric('f1_score', score)
            mlflow.log_metric('cv_std', cv_scores.std())
        
        logger.info(f"Trial {trial.number}: F1={score:.4f}")
        return score
        
    except Exception as e:
        logger.error(f"Erreur dans le trial {trial.number}: {e}")
        return 0.0

def train_best_model(best_params):
    """Entraîne le modèle final avec les meilleurs paramètres"""
    train_df = pd.read_csv('data/train.csv')
    test_df = pd.read_csv('data/test.csv')
    
    X_train = train_df.drop('target', axis=1)
    y_train = train_df['target']
    X_test = test_df.drop('target', axis=1)
    y_test = test_df['target']
    
    with mlflow.start_run(tags={"type": "best_model"}):
        # Entraînement final
        model = RandomForestClassifier(**best_params, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        
        # Prédictions
        y_pred = model.predict(X_test)
        
        # Métriques
        metrics = {
            'f1_score': f1_score(y_test, y_pred, average='weighted'),
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted'),
            'recall': recall_score(y_test, y_pred, average='weighted')
        }
        
        # Log dans MLflow
        mlflow.log_params(best_params)
        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, metric_value)
        
        # Log du modèle dans l'UI MLflow
        mlflow.sklearn.log_model(model, 'best_model')
        
        logger.info(f"Modèle optimal entraîné - Métriques: {metrics}")
        return model, metrics

if __name__ == "__main__":
    logger.info("Démarrage de l'optimisation des hyperparamètres...")
    
    # 1. Configuration MLflow
    # On utilise localhost par défaut si la variable d'env n'est pas définie
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("hyperparameter-optimization")

    # 2. Création de l'étude Optuna
    study = optuna.create_study(
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=42)
    )
    
    # 3. Callback MLflow pour Optuna
    mlflow_callback = MLflowCallback(
        tracking_uri=tracking_uri, 
        metric_name="f1_score"
    )
    
    # 4. Lancement de l'optimisation
    study.optimize(
        objective, 
        n_trials=5,  
        callbacks=[mlflow_callback],
        show_progress_bar=True
    )
    
    # 5. Entraînement du meilleur modèle
    logger.info("Entraînement du modèle avec les meilleurs paramètres...")
    best_model, metrics = train_best_model(study.best_params)
    
    # 6. SAUVEGARDE LOCALE (C'est la partie importante pour app.py !)
    logger.info("Sauvegarde du modèle en local pour l'API...")
    if os.path.exists("model_export"):
        shutil.rmtree("model_export") # Nettoie l'ancien dossier s'il existe
        
    mlflow.sklearn.save_model(best_model, "model_export")
    logger.info("✓ Modèle sauvegardé avec succès dans ./model_export")