
from fastapi import FastAPI
from pydantic import BaseModel, Field

from api.services.rag_service import classify_ticket

app = FastAPI(
    title="SupportMind V2 API",
    description="IT ticket classification and RAG-based troubleshooting",
    version="1.0.0"
)


# Modèle de requête
class TicketRequest(BaseModel):
    ticket: str = Field(min_length=1)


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
