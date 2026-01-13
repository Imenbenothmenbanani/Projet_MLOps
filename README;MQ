# Mini-projet MLOps - Détection du Cancer du Sein

## 📋 Table des matières

1. [Introduction](#introduction)
2. [Cas d'usage](#cas-dusage)
3. [Architecture du projet](#architecture-du-projet)
4. [Gestion du code (Git)](#gestion-du-code-git)
5. [Conteneurisation (Docker)](#conteneurisation-docker)
6. [Versioning des données (DVC)](#versioning-des-données-dvc)
7. [Experiment Tracking (MLflow)](#experiment-tracking-mlflow)
8. [Pipeline MLOps (ZenML)](#pipeline-mlops-zenml)
9. [Optimisation (Optuna)](#optimisation-optuna)
10. [CI/CD (GitLab CI)](#cicd-gitlab-ci)
11. [Déploiement (Serving)](#déploiement-serving)
12. [Guide d'utilisation](#guide-dutilisation)
13. [Livrables](#livrables)

---

## Introduction

Ce projet MLOps implémente un workflow complet de bout en bout pour la détection du cancer du sein. Il couvre tous les aspects du cycle de vie d'un modèle de machine learning : de la gestion du code et des données jusqu'au déploiement et au monitoring.

### Objectifs réalisés

✅ **Reproductibilité** : Code versionné (Git), données versionnées (DVC), configurations tracées  
✅ **Traçabilité** : Version Git + version données + runs MLflow + exécution pipeline ZenML  
✅ **Déploiement** : API d'inférence stable avec simulation de mise à jour (v1 → v2) et rollback  
✅ **Optimisation** : Hyperparameter tuning avec Optuna  
✅ **CI/CD** : Pipeline GitLab CI avec tests et build d'images Docker  
✅ **Monitoring** : Interface Streamlit pour visualisation et prédiction

---

## Cas d'usage

### Dataset

- **Source** : Breast Cancer Wisconsin Dataset (scikit-learn)
- **Type** : Classification binaire (Bénin/Malin)
- **Features** : 30 caractéristiques numériques (rayon, texture, périmètre, etc.)
- **Taille** : ~570 échantillons
- **Split** : 70% train / 30% test (random_state=42)

### Modèle Baseline

- **Algorithme** : Random Forest Classifier
- **Paramètres par défaut** : Configuration standard de scikit-learn
- **Métrique principale** : **F1-score (weighted)** - métrique équilibrée pour classification binaire
- **Métriques secondaires** : Accuracy, Precision, Recall, ROC-AUC

### Performance

Le modèle optimisé atteint des performances élevées grâce à l'optimisation des hyperparamètres avec Optuna.

---

## Architecture du projet

```
mlops-breast-cancer/
├── .dvc/                    # Configuration DVC
├── .zen/                    # Configuration ZenML
├── data/                    # Données versionnées avec DVC
│   ├── train.csv.dvc
│   └── test.csv.dvc
├── src/                     # Code source
│   ├── data_loader.py      # Chargement et préparation des données
│   ├── train.py            # Pipeline d'entraînement baseline
│   ├── evaluate.py         # Évaluation du modèle
│   ├── optimize.py         # Optimisation Optuna
│   ├── zenml_pipeline.py   # Pipeline ZenML multi-modèles
│   ├── app.py              # API FastAPI pour inférence
│   └── interface.py        # Interface Streamlit
├── mlruns/                  # Runs MLflow (local)
├── mlartifacts/            # Artéfacts MLflow
├── model_export/           # Modèle exporté pour l'API
├── Dockerfile              # Image Docker pour entraînement
├── docker-compose.yml      # Stack complète (MLflow + API)
├── requirements.txt        # Dépendances Python
├── .gitlab-ci.yml          # Pipeline CI/CD GitLab
└── README.md               # Ce fichier
```

### Modules principaux

- **`data_loader.py`** : Charge le dataset Breast Cancer et le split en train/test
- **`train.py`** : Pipeline d'entraînement complet avec logging MLflow
- **`evaluate.py`** : Évaluation détaillée avec métriques et matrices de confusion
- **`optimize.py`** : Optimisation des hyperparamètres avec Optuna (5-10 trials)
- **`zenml_pipeline.py`** : Pipeline ZenML comparant 3 modèles (RF, LR, SVM)
- **`app.py`** : API FastAPI avec endpoint `/predict`
- **`interface.py`** : Interface utilisateur Streamlit pour prédictions interactives

---

## Gestion du code (Git)

### Structure du repository

- **Branches** : `main` (production), `dev` (développement)
- **Tags** : `v1.0.0`, `v2.0.0` pour versioning des releases
- **Commits** : Messages clairs et descriptifs pour chaque étape

### Fichiers Git

- `.gitignore` : Exclusion des données brutes, cache Python, MLflow local
- Structure claire et modulaire du code source

---

## Conteneurisation (Docker)

### Dockerfile

Le `Dockerfile` crée une image pour l'entraînement du modèle :

```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY src/ /app/src
COPY data/ /app/data
CMD ["python", "src/train.py"]
```

### Docker Compose

Le fichier `docker-compose.yml` orchestre la stack complète :

```yaml
version: '3'
services:
  mlflow:
    image: ghcr.io/mlflow/mlflow:v2.0.1
    ports:
      - "5000:5000"
    command: mlflow ui --host 0.0.0.0

  inference:
    build: .
    ports:
      - "8000:8000"
    command: uvicorn src.app:app --host 0.0.0.0 --port 8000
```

**Services** :
- **MLflow** : Interface de tracking des expériences (port 5000)
- **Inference** : API FastAPI pour les prédictions (port 8000)

### Commandes Docker

```bash
# Build de l'image
docker build -t mlops-breast-cancer .

# Lancement avec Docker Compose
docker-compose up -d

# Arrêt des services
docker-compose down
```

---

## Versioning des données (DVC)

### Configuration DVC

Les données sont versionnées avec DVC pour éviter de stocker de gros fichiers dans Git.

### Fichiers DVC

- `data/train.csv.dvc` : Pointeur vers train.csv (hash MD5)
- `data/test.csv.dvc` : Pointeur vers test.csv (hash MD5)

### Commandes DVC

```bash
# Initialisation DVC (déjà fait)
dvc init

# Ajout des données au tracking
dvc add data/train.csv data/test.csv

# Configuration remote (exemple avec Google Drive, S3, etc.)
dvc remote add -d myremote <remote_url>

# Push des données vers le remote
dvc push

# Pull des données depuis le remote
dvc pull

# Vérification de la reproductibilité
dvc repro  # Si dvc.yaml existe
```

### Reproductibilité

DVC garantit la reproductibilité en :
- Stockant les hash MD5 des fichiers de données
- Permettant de récupérer exactement les mêmes données via `dvc pull`
- Traçant les versions de données avec les versions de code

---

## Experiment Tracking (MLflow)

### Configuration

MLflow est configuré pour tracker :
- **Paramètres** : Hyperparamètres du modèle
- **Métriques** : F1-score, accuracy, precision, recall, ROC-AUC
- **Artéfacts** : Modèles sauvegardés, matrices de confusion, rapports

### Expériences MLflow

1. **`production-pipeline`** : Runs du pipeline d'entraînement principal
2. **`hyperparameter-optimization`** : Runs d'optimisation Optuna
3. **`zenml-production`** : Runs du pipeline ZenML multi-modèles

### Runs réalisés

- ✅ **Run baseline** : Modèle avec paramètres par défaut
- ✅ **Runs de variations** : Différentes configurations d'hyperparamètres
- ✅ **Run optimisé** : Meilleur modèle trouvé par Optuna
- ✅ **Runs ZenML** : Comparaison de 3 modèles (RF, LR, SVM)

### Interface MLflow

Accéder à l'interface MLflow :
```bash
# Localement
mlflow ui --port 5000

# Ou via Docker Compose
docker-compose up mlflow
```

Puis ouvrir : `http://localhost:5000`

![Interface MLflow - Vue générale](images/mlflow_generale.png)

*Vue générale de l'interface MLflow avec les expériences et runs*

![Comparaison des runs MLflow](images/mlflow_Compared.png)

*Comparaison des différents runs et leurs métriques*

### Exemple de logging

```python
with mlflow.start_run():
    mlflow.log_params(BEST_PARAMS)
    mlflow.log_metric("f1_score", f1_score)
    mlflow.sklearn.log_model(model, "best_model")
```

---

## Pipeline MLOps (ZenML)

### Architecture du pipeline

Le pipeline ZenML (`zenml_pipeline.py`) implémente un workflow complet :

```
load_data → [train_rf, train_lr, train_svm] → [eval_rf, eval_lr, eval_svm] → select_best → save_model
```

![Pipeline ZenML - Vue d'ensemble](images/piplinemodel.png)

*Vue d'ensemble du pipeline ZenML*

![Pipeline ZenML - Multi-modèles](images/pipline-miltimodel.png)

*Architecture du pipeline multi-modèles (RF, LR, SVM)*

![Code du pipeline ZenML](images/pipelines.py.png)

*Implémentation du pipeline dans zenml_pipeline.py*

### Étapes du pipeline

1. **`load_data_step`** : Charge train.csv et test.csv
2. **`train_rf_step`** : Entraîne un Random Forest avec paramètres optimisés
3. **`train_lr_step`** : Entraîne une Logistic Regression
4. **`train_svm_step`** : Entraîne un SVM
5. **`evaluate_model_step`** : Évalue chaque modèle (F1-score)
6. **`select_best_model_step`** : Compare les scores et sélectionne le meilleur
7. **`save_model_local_step`** : Sauvegarde le modèle gagnant pour l'API

### Exécution du pipeline

```bash
# Initialisation ZenML (si nécessaire)
zenml init

# Exécution du pipeline
python src/zenml_pipeline.py
```

### Résultats

Le pipeline compare automatiquement les 3 modèles et sélectionne celui avec le meilleur F1-score. Le modèle gagnant est sauvegardé dans `model_export/` pour être utilisé par l'API.

---

## Optimisation (Optuna)

### Configuration

L'optimisation est implémentée dans `optimize.py` avec :
- **Nombre de trials** : 5-10 (configurable)
- **Hyperparamètres optimisés** :
  - `n_estimators` : 50-300
  - `max_depth` : 3-15
  - `min_samples_split` : 2-10
  - `min_samples_leaf` : 1-5
  - `max_features` : ['sqrt', 'log2']
  - `bootstrap` : [True, False]
- **Métrique d'optimisation** : F1-score (weighted) via cross-validation (CV=5)
- **Sampler** : TPE (Tree-structured Parzen Estimator)

### Intégration MLflow

Chaque trial Optuna est automatiquement loggé dans MLflow via `MLflowCallback`.

### Exécution

```bash
python src/optimize.py
```

### Résultats

Le script :
1. Lance l'optimisation sur 5 trials
2. Log chaque trial dans MLflow
3. Entraîne le meilleur modèle avec les paramètres optimaux
4. Sauvegarde le modèle dans `model_export/` pour l'API

### Meilleurs paramètres trouvés

```python
BEST_PARAMS = {
    'n_estimators': 267,
    'max_depth': 7,
    'min_samples_split': 5,
    'min_samples_leaf': 1,
    'max_features': 'log2',
    'bootstrap': False
}
```

---

## CI/CD (GitLab CI)

### Configuration

Le fichier `.gitlab-ci.yml` définit un pipeline CI/CD avec :

#### Stage : Test
- **`lint`** : Vérification du code avec flake8
- **`smoke_test`** : Test rapide du pipeline (planifié via cron)

#### Stage : Build
- **`build_image`** : Build de l'image Docker et push vers registry

### Pipeline GitLab CI

```yaml
stages:
  - test
  - build

lint:
  stage: test
  script:
    - pip install flake8
    - flake8 src/

build_image:
  stage: build
  script:
    - docker build -t mlops-breast-cancer .
    - docker push <registry>/mlops-breast-cancer

smoke_test:
  stage: test
  script:
    - python src/train.py
  trigger: cron  # Planifié via GitLab
```

### Exécution

Le pipeline s'exécute automatiquement :
- À chaque push sur les branches principales
- Via déclenchement manuel
- Selon un planning cron pour les smoke tests

---

## Déploiement (Serving)

### API FastAPI

L'API d'inférence est implémentée dans `src/app.py` :

#### Endpoint

- **POST `/predict`** : Prédiction d'un échantillon
  - **Input** : JSON avec liste de 30 features
  - **Output** : Prédiction "M" (Malin) ou "B" (Bénin)

#### Exemple de requête

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"features": [15.0, 20.0, ..., 0.5]}'
```

#### Exemple de réponse

```json
{
  "prediction": "B"
}
```

![Interface FastAPI](images/fastapi.png)

*Interface de documentation interactive FastAPI (Swagger UI)*

![Réponse de l'API FastAPI](images/reponse_fastAPI.png)

*Exemple de réponse de l'endpoint `/predict`*

### Interface Streamlit

L'interface utilisateur (`src/interface.py`) permet :
- Saisie interactive des 30 features via sliders
- Visualisation de la prédiction avec probabilités
- Affichage des données envoyées au modèle

#### Lancement

```bash
streamlit run src/interface.py
```

![Interface Streamlit](images/streamlit.png)

*Interface utilisateur Streamlit pour les prédictions interactives*

![Résultat de prédiction](images/resultat_prediction.png)

*Exemple de résultat de prédiction avec probabilités*

### Déploiement avec Docker Compose

```bash
# Démarrage de la stack complète
docker-compose up -d

# Vérification des services
docker-compose ps

# Logs
docker-compose logs -f inference
```

### Simulation v1 → v2 + Rollback

Pour simuler une mise à jour de modèle :

1. **Version 1** : Entraîner et déployer un modèle baseline
   ```bash
   python src/train.py
   docker-compose up -d inference
   ```

2. **Version 2** : Entraîner un nouveau modèle optimisé
   ```bash
   python src/optimize.py
   # Le modèle est automatiquement mis à jour dans model_export/
   docker-compose restart inference
   ```

3. **Rollback** : Revenir à la version précédente
   ```bash
   git checkout v1.0.0
   python src/train.py
   docker-compose restart inference
   ```

---

## Guide d'utilisation

### Prérequis

- Python 3.10+
- Docker et Docker Compose
- Git
- DVC (pour le versioning des données)

### Installation

```bash
# Clone du repository
git clone <repository_url>
cd mlops-breast-cancer

# Installation des dépendances
pip install -r requirements.txt

# Initialisation DVC (si nécessaire)
dvc init
dvc pull  # Pour récupérer les données
```

### Workflow complet

#### 1. Préparation des données

```bash
# Génération des données train/test
python src/data_loader.py

# Vérification DVC
dvc status
```

#### 2. Entraînement baseline

```bash
# Pipeline d'entraînement avec MLflow
python src/train.py
```

#### 3. Optimisation des hyperparamètres

```bash
# Optimisation avec Optuna (5 trials)
python src/optimize.py
```

#### 4. Pipeline ZenML

```bash
# Comparaison de 3 modèles et sélection du meilleur
python src/zenml_pipeline.py
```

#### 5. Déploiement

```bash
# Démarrage de la stack (MLflow + API)
docker-compose up -d

# Vérification
curl http://localhost:8000/docs  # Documentation FastAPI
```

#### 6. Interface utilisateur

```bash
# Lancement de l'interface Streamlit
streamlit run src/interface.py
```

### Commandes utiles

```bash
# MLflow UI
mlflow ui --port 5000

# Vérification des runs MLflow
mlflow runs list

# Test de l'API
python -c "
import requests
import json
data = {'features': [15.0] * 30}
response = requests.post('http://localhost:8000/predict', json=data)
print(response.json())
"

# Logs Docker
docker-compose logs -f

# Nettoyage
docker-compose down
rm -rf mlruns/ model_export/
```

---

## Livrables

### ✅ Code source

- [x] Repository GitLab/GitHub avec structure claire
- [x] Code modulaire et bien organisé
- [x] README détaillé (ce fichier)

### ✅ Docker

- [x] `Dockerfile` pour l'entraînement
- [x] `docker-compose.yml` pour la stack complète
- [x] Images Docker fonctionnelles

### ✅ DVC

- [x] Configuration DVC (`.dvc/config`)
- [x] Fichiers `.dvc` pour train.csv et test.csv
- [x] Preuve de reproductibilité (hash MD5 tracés)

### ✅ MLflow

- [x] Runs baseline et variations
- [x] Logging des paramètres, métriques et artefacts
- [x] Interface MLflow accessible
- [x] Captures d'écran disponibles (dans le repo ou documentation)

### ✅ ZenML

- [x] Pipeline complet : data → train → eval → export
- [x] Plusieurs exécutions (baseline + variations)
- [x] Comparaison de modèles multiples

### ✅ Optuna

- [x] Étude d'optimisation (5-10 trials)
- [x] Optimisation de 6 hyperparamètres
- [x] Comparaison baseline vs optimisé

### ✅ GitLab CI

- [x] `.gitlab-ci.yml` configuré
- [x] Stages : test (lint, smoke) et build
- [x] Pipeline fonctionnel

### ✅ Déploiement

- [x] API FastAPI stable (`/predict`)
- [x] Déploiement via Docker Compose
- [x] Interface Streamlit pour utilisation interactive
- [x] Documentation de la simulation v1 → v2 + rollback

### 📊 Métriques et performances

- Métrique principale : **F1-score (weighted)**
- Modèle optimisé : Random Forest avec paramètres Optuna
- Performance : Excellente sur le dataset Breast Cancer

---

## Auteur

Projet réalisé dans le cadre du cours MLOps 2025-26  
Dr. Salah Gontara

---

## Licence

Ce projet est à des fins éducatives.
