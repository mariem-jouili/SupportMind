
from pathlib import Path
import joblib

# Racine du projet SupportMind
BASE_DIR = Path(__file__).resolve().parents[2]

# Chemins des modèles entraînés
MODEL_DIR = BASE_DIR / "models"

# Charger les modèles une seule fois
vectorizer = joblib.load(
    MODEL_DIR / "tfidf_vectorizer.joblib"
)

svm = joblib.load(
    MODEL_DIR / "svm_classifier.joblib"
)


def classify_ticket(ticket: str) -> str:
    """
    Predict the category of an IT support ticket.
    """

    # Transformer le texte en vecteur TF-IDF
    ticket_vector = vectorizer.transform([ticket])

    # Prédire la catégorie avec SVM
    predicted_category = svm.predict(ticket_vector)[0]

    return str(predicted_category)
