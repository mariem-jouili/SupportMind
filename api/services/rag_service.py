from pathlib import Path
import joblib
import chromadb
from sentence_transformers import SentenceTransformer
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai import errors as genai_errors

# Racine du projet SupportMind
BASE_DIR = Path(__file__).resolve().parents[2]

# Charger les variables d'environnement
load_dotenv(BASE_DIR / ".env")

# Récupérer la clé Gemini
gemini_api_key = os.getenv("GEMINI_API_KEY")

if not gemini_api_key:
    raise RuntimeError(
        "GEMINI_API_KEY introuvable dans le fichier .env"
    )

# Initialiser le client Gemini
gemini_client = genai.Client(
    api_key=gemini_api_key
)

# Modèle Gemini utilisé
LLM_MODEL = "gemini-3.5-flash-lite"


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
# Charger le modèle d'embeddings
embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

# Connexion à la base vectorielle persistante
chroma_client = chromadb.PersistentClient(
    path=str(BASE_DIR / "data" / "processed" / "chroma_db")
)

collection = chroma_client.get_collection(
    name="supportmind_it_knowledge"
)


def retrieve_articles(ticket: str, top_k: int = 3):
    """
    Classify the ticket and retrieve relevant
    documentation filtered by category.
    """

    # 1. Classification SVM
    category = classify_ticket(ticket)

    # 2. Génération de l'embedding
    query_embedding = embedding_model.encode(
        ticket,
        normalize_embeddings=True
    )

    # 3. Recherche vectorielle filtrée
    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=top_k,
        where={"category": category},
        include=["metadatas", "documents", "distances"]
    )

    # 4. Construire la liste des articles
    articles = []

    for i, metadata in enumerate(results["metadatas"][0]):
        articles.append({
            "rank": i + 1,
            "article_id": metadata["article_id"],
            "topic": metadata["topic"],
            "category": metadata["category"],
            "distance": round(results["distances"][0][i], 4),
            "content": results["documents"][0][i]
        })

    return category, articles


# Charger le modèle d'embeddings
embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

# Connexion à la base vectorielle persistante
chroma_client = chromadb.PersistentClient(
    path=str(BASE_DIR / "data" / "processed" / "chroma_db")
)

collection = chroma_client.get_collection(
    name="supportmind_it_knowledge"
)


def retrieve_articles(ticket: str, top_k: int = 3):
    """
    Classify the ticket and retrieve relevant
    documentation filtered by category.
    """

    # 1. Classification SVM
    category = classify_ticket(ticket)

    # 2. Génération de l'embedding
    query_embedding = embedding_model.encode(
        ticket,
        normalize_embeddings=True
    )

    # 3. Recherche vectorielle filtrée

    # Recherche ChromaDB avec gestion des erreurs
    try:
        results = collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            where={"category": category},
            include=["metadatas", "documents", "distances"]
        )

    except Exception as e:
        raise RuntimeError(
            "Knowledge base retrieval is temporarily unavailable."
        ) from e


    # 4. Construire la liste des articles
    articles = []

    for i, metadata in enumerate(results["metadatas"][0]):
        articles.append({
            "rank": i + 1,
            "article_id": metadata["article_id"],
            "topic": metadata["topic"],
            "category": metadata["category"],
            "distance": round(results["distances"][0][i], 4),
            "content": results["documents"][0][i]
        })

    return category, articles

# Instructions du modèle Gemini
SYSTEM_PROMPT = """
You are SupportMind V2, an IT troubleshooting assistant.

Use only the retrieved knowledge base articles to help
users diagnose and resolve IT problems.

Rules:
1. Use only retrieved documentation as evidence.
2. Never invent troubleshooting procedures.
3. Check whether each article applies to the user's problem.
4. Do not assume the user's environment or configuration.
5. Do not apply site-to-site VPN procedures to a client VPN
   unless the user confirms it is a site-to-site VPN.
6. If important information is missing, ask a specific
   clarification question before recommending specialized steps.
7. Provide clear, numbered steps only when supported by
   relevant documentation.
8. Cite the article IDs for every technical recommendation.
9. Respect security notes and escalation procedures.
10. Never recommend bypassing security controls.
11. If documentation is insufficient, explicitly state
    its limitations.

Response format:
- Detected category
- Problem summary
- Relevant documentation
- Possible causes
- Recommended troubleshooting steps (if applicable)
- Clarification questions (if necessary)
- Escalation
- Sources
"""


def build_context(articles):
    """
    Build the documentation context for Gemini.
    """
    context_parts = []

    for article in articles:
        part = (
            f"Article ID: {article['article_id']}\n"
            f"Topic: {article['topic']}\n"
            f"Category: {article['category']}\n"
            f"Content:\n{article['content']}"
        )
        context_parts.append(part)

    return "\n\n---\n\n".join(context_parts)


def generate_resolution(ticket: str, top_k: int = 3):
    """
    Generate an IT troubleshooting response using RAG.
    """

    # 1. Classification + recherche documentaire
    category, articles = retrieve_articles(ticket, top_k)

    # 2. Construire le contexte
    context = build_context(articles)

    # 3. Préparer le prompt
    user_prompt = f"""
USER IT PROBLEM:
{ticket}

PREDICTED CATEGORY:
{category}

RETRIEVED KNOWLEDGE BASE:
{context}

Generate a troubleshooting response based only on
the relevant documentation.
"""


    # 4. Appeler Gemini avec gestion des erreurs
    try:
        response = gemini_client.models.generate_content(
            model=LLM_MODEL,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.2,
                max_output_tokens=1500
            )
        )

    except genai_errors.APIError as e:
        # Ne pas exposer les détails techniques de Gemini
        raise RuntimeError(
            "Gemini service is temporarily unavailable."
        ) from e

    # Vérifier que Gemini a généré une réponse
    if not response.text or not response.text.strip():
        raise RuntimeError(
            "Gemini returned an empty response."
        )


    # 5. Retourner les résultats
    return {
        "ticket": ticket,
        "predicted_category": category,
        "retrieved_articles": articles,
        "resolution": response.text
    }


