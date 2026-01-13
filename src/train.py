import mlflow
mlflow.set_tracking_uri("http://localhost:5000")
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
import pandas as pd

def train_model(model_type='rf', params=None):
    if params is None:
        params = {}
    train_df = pd.read_csv('data/train.csv')
    X = train_df.drop('target', axis=1)
    y = train_df['target']
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    with mlflow.start_run():
        if model_type == 'rf':
            model = RandomForestClassifier(**params)
        elif model_type == 'svm':
            from sklearn.svm import SVC
            model = SVC(**params)
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        f1 = f1_score(y_val, preds)
        mlflow.log_params(params)
        mlflow.log_metric('f1_score', f1)
        mlflow.sklearn.log_model(model, 'model')
        print(f"F1: {f1}")

if __name__ == "__main__":
    # Baseline RF
    train_model('rf', {'n_estimators': 100, 'max_depth': 5})
    # Variation SVM
    train_model('svm', {'C': 1.0, 'kernel': 'linear'})