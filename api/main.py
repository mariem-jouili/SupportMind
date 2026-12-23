
from fastapi import FastAPI
from fastapi import HTTPException
from api.services.rag_service import classify_ticket
from api.services.rag_service import retrieve_articles
from api.services.rag_service import generate_resolution
app = FastAPI(
    title="SupportMind V2 API",
    description="IT ticket classification and RAG-based troubleshooting",
    version="1.0.0"
)


# Modèle de requête

from pydantic import BaseModel, Field, field_validator


class TicketRequest(BaseModel):
    ticket: str = Field(
        min_length=1,
        max_length=2000,
        description="Description of the IT problem"
    )

    @field_validator("ticket")
    @classmethod
    def validate_ticket(cls, value: str) -> str:

        # Supprimer les espaces inutiles
        value = value.strip()

        # Refuser les tickets vides
        if not value:
            raise ValueError(
                "Ticket cannot be empty or contain only spaces."
            )

        return value



# Vérifier le fonctionnement de l'API
@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": "SupportMind V2",
        "message": "API is running successfully"
    }


# Classifier un ticket IT
@app.post("/classify")
def classify(request: TicketRequest):
    category = classify_ticket(request.ticket)

    return {
        "ticket": request.ticket,
        "predicted_category": category
    }


@app.post("/retrieve")
def retrieve(request: TicketRequest):

    try:
        category, articles = retrieve_articles(
            request.ticket,
            top_k=3
        )

    except RuntimeError:
        raise HTTPException(
            status_code=503,
            detail="Knowledge base retrieval is temporarily unavailable."
        )

    return {
        "ticket": request.ticket,
        "predicted_category": category,
        "retrieved_articles": articles,
        "total_articles": len(articles)
    }



@app.post("/resolve")
def resolve(request: TicketRequest):

    try:
        # Exécuter le pipeline RAG complet
        result = generate_resolution(
            ticket=request.ticket,
            top_k=3
        )

        return result

    except RuntimeError:
        # Retourner une erreur claire sans exposer
        # les détails internes du service Gemini
        raise HTTPException(
            status_code=503,
            detail="IT resolution service is temporarily unavailable."
        )

