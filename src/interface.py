import streamlit as st
import mlflow.sklearn
import pandas as pd
import numpy as np

# 1. Configuration de la page
st.set_page_config(
    page_title="Détection Cancer du Sein",
    page_icon="🏥",
    layout="wide"
)

# 2. Chargement du modèle (avec cache pour la rapidité)
@st.cache_resource
def load_model():
    try:
        # On charge le modèle depuis le dossier local exporté par ta pipeline
        return mlflow.sklearn.load_model("model_export")
    except Exception as e:
        st.error(f"Erreur: Impossible de charger le modèle. Assurez-vous que le dossier 'model_export' existe. ({e})")
        return None

model = load_model()

# 3. Titre et Description
st.title("🏥 Prédiction du Cancer du Sein (MLOps)")
st.markdown("""
Cette application utilise un modèle **Random Forest** optimisé pour prédire si une tumeur est :
*   **Benign (B)** : Bénigne (sans danger immédiat)
*   **Malignant (M)** : Maligne (Cancéreuse)
""")

# 4. Définition des 30 colonnes (Features) exactes du dataset
feature_names = [
    'mean radius', 'mean texture', 'mean perimeter', 'mean area', 'mean smoothness',
    'mean compactness', 'mean concavity', 'mean concave points', 'mean symmetry', 'mean fractal dimension',
    'radius error', 'texture error', 'perimeter error', 'area error', 'smoothness error',
    'compactness error', 'concavity error', 'concave points error', 'symmetry error', 'fractal dimension error',
    'worst radius', 'worst texture', 'worst perimeter', 'worst area', 'worst smoothness',
    'worst compactness', 'worst concavity', 'worst concave points', 'worst symmetry', 'worst fractal dimension'
]

# 5. Création du formulaire de saisie
st.sidebar.header("Paramètres de la tumeur")
st.sidebar.info("Modifiez les valeurs ci-dessous ou utilisez les valeurs par défaut.")

input_data = {}

# On divise l'écran en 3 colonnes pour mettre les 30 sliders
col1, col2, col3 = st.columns(3)

# On boucle pour créer les champs automatiquement
with st.form("prediction_form"):
    for i, col_name in enumerate(feature_names):
        # On distribue les champs dans les colonnes
        if i < 10:
            current_col = col1
        elif i < 20:
            current_col = col2
        else:
            current_col = col3
            
        with current_col:
            # On met une valeur par défaut moyenne pour éviter d'avoir tout à 0
            input_data[col_name] = st.number_input(
                label=col_name,
                value=15.0 if 'radius' in col_name else 0.5, # Valeurs fictives par défaut
                format="%.4f"
            )
    
    # Bouton de validation centré
    submitted = st.form_submit_button("Lancer la Prédiction 🚀", use_container_width=True)

# 6. Logique de prédiction
if submitted and model:
    # Création du DataFrame
    df = pd.DataFrame([input_data])
    
    # Prédiction
    prediction = model.predict(df)[0]
    probabilities = model.predict_proba(df)[0]
    
    st.divider()
    
    # Affichage du résultat
    if prediction == 0: # 0 est souvent mappé à Malignant ou Benign selon l'encodage, ajustons selon ton API
        # Dans ton API précédente tu as mis : "M" if pred == 0 else "B"
        result_text = "MALIGNE (Cancéreuse)"
        result_color = "red"
        proba = probabilities[0]
    else:
        result_text = "BÉNIGNE (Saine)"
        result_color = "green"
        proba = probabilities[1]

    st.subheader("Résultat de l'analyse :")
    
    # Affichage en gros avec couleur
    st.markdown(f":{result_color}[**Tumeur détectée : {result_text}**]")
    
    # Barre de confiance
    st.write(f"Confiance du modèle : {proba:.2%}")
    st.progress(proba)

    # Affichage des données brutes envoyées (pour debug)
    with st.expander("Voir les données envoyées au modèle"):
        st.dataframe(df)