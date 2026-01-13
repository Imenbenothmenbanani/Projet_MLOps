import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from zenml import step, pipeline
from typing import Tuple, Annotated
import shutil
import os
import logging

# Configuration du logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- ÉTAPE 1 : Chargement des données ---
@step
def load_data_step() -> Tuple[
    Annotated[pd.DataFrame, "train_df"], 
    Annotated[pd.DataFrame, "test_df"]
]:
    """Charge les données train et test."""
    train_df = pd.read_csv('data/train.csv')
    test_df = pd.read_csv('data/test.csv')
    return train_df, test_df

# --- ÉTAPE 2 : Entraînement des 3 Modèles ---

# Modèle 1 : Random Forest (Avec tes meilleurs paramètres)
@step
def train_rf_step(train_df: pd.DataFrame) -> Annotated[RandomForestClassifier, "rf_model"]:
    X = train_df.drop('target', axis=1)
    y = train_df['target']
    
    # Tes paramètres optimisés
    params = {
        'n_estimators': 267, 'max_depth': 7, 'min_samples_split': 5,
        'min_samples_leaf': 1, 'max_features': 'log2', 'bootstrap': False
    }
    
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("zenml-production")
    with mlflow.start_run(run_name="train_rf", nested=True):
        model = RandomForestClassifier(**params, random_state=42, n_jobs=-1)
        model.fit(X, y)
        mlflow.log_params(params)
    return model

# Modèle 2 : Logistic Regression (Modèle simple et rapide)
@step
def train_lr_step(train_df: pd.DataFrame) -> Annotated[LogisticRegression, "lr_model"]:
    X = train_df.drop('target', axis=1)
    y = train_df['target']
    
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("zenml-production")
    with mlflow.start_run(run_name="train_lr", nested=True):
        # max_iter augmenté pour éviter les erreurs de convergence
        model = LogisticRegression(max_iter=1000, random_state=42)
        model.fit(X, y)
    return model

# Modèle 3 : SVM (Support Vector Machine)
@step
def train_svm_step(train_df: pd.DataFrame) -> Annotated[SVC, "svm_model"]:
    X = train_df.drop('target', axis=1)
    y = train_df['target']
    
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("zenml-production")
    with mlflow.start_run(run_name="train_svm", nested=True):
        # probability=True est nécessaire pour predict_proba dans l'interface
        model = SVC(probability=True, random_state=42)
        model.fit(X, y)
    return model

# --- ÉTAPE 3 : Évaluation Générique ---
@step
def evaluate_model_step(
    model: object, 
    test_df: pd.DataFrame, 
    model_name: str
) -> Annotated[float, "f1_score"]:
    """Évalue n'importe quel modèle scikit-learn."""
    X_test = test_df.drop('target', axis=1)
    y_test = test_df['target']
    
    preds = model.predict(X_test)
    f1 = f1_score(y_test, preds, average='weighted')
    
    # Log dans MLflow avec le nom du modèle
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("zenml-production")
    with mlflow.start_run(run_name=f"eval_{model_name}", nested=True):
        mlflow.log_metric("f1_score", f1)
        
    logger.info(f"Modèle {model_name} - F1 Score: {f1:.4f}")
    return f1

# --- ÉTAPE 4 : Comparaison et Sélection du Champion ---
@step
def select_best_model_step(
    rf_model: RandomForestClassifier, rf_score: float,
    lr_model: LogisticRegression, lr_score: float,
    svm_model: SVC, svm_score: float
) -> Annotated[object, "best_model"]:
    """Compare les scores et retourne le meilleur modèle."""
    
    scores = {
        "RandomForest": rf_score,
        "LogisticRegression": lr_score,
        "SVM": svm_score
    }
    
    # Trouver le nom du meilleur modèle
    best_model_name = max(scores, key=scores.get)
    best_score = scores[best_model_name]
    
    logger.info("="*30)
    logger.info(f"🏆 GAGNANT : {best_model_name} avec F1={best_score:.4f}")
    logger.info("="*30)
    
    # Retourner l'objet modèle correspondant
    if best_model_name == "RandomForest":
        return rf_model
    elif best_model_name == "LogisticRegression":
        return lr_model
    else:
        return svm_model

# --- ÉTAPE 5 : Sauvegarde du Champion ---
@step
def save_model_local_step(model: object):
    """Sauvegarde le modèle gagnant localement pour app.py."""
    if os.path.exists("model_export"):
        shutil.rmtree("model_export")
        
    mlflow.sklearn.save_model(model, "model_export")
    logger.info("✓ Meilleur modèle sauvegardé dans ./model_export")

# --- DÉFINITION DE LA PIPELINE ---
@pipeline(enable_cache=False)
def multi_model_pipeline():
    # 1. Chargement
    train_df, test_df = load_data_step()
    
    # 2. Entraînement en parallèle
    rf = train_rf_step(train_df)
    lr = train_lr_step(train_df)
    svm = train_svm_step(train_df)
    
    # 3. Évaluation en parallèle
    rf_f1 = evaluate_model_step(rf, test_df, "RandomForest")
    lr_f1 = evaluate_model_step(lr, test_df, "LogisticRegression")
    svm_f1 = evaluate_model_step(svm, test_df, "SVM")
    
    # 4. Sélection du meilleur
    best_model = select_best_model_step(
        rf, rf_f1,
        lr, lr_f1,
        svm, svm_f1
    )
    
    # 5. Sauvegarde du champion
    save_model_local_step(best_model)

if __name__ == "__main__":
    # Lancement
    multi_model_pipeline()