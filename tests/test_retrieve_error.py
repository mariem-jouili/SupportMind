
from unittest.mock import patch
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_retrieve_unavailable():

    # Simuler une panne du service de recherche
    with patch(
        "api.main.retrieve_articles",
        side_effect=RuntimeError(
            "Knowledge base retrieval is temporarily unavailable."
        )
    ):

        response = client.post(
            "/retrieve",
            json={
                "ticket": "My VPN keeps disconnecting."
            }
        )

    # Vérifier le code HTTP
    assert response.status_code == 503

    # Vérifier le message retourné
    assert response.json() == {
        "detail": (
            "Knowledge base retrieval is temporarily unavailable."
        )
    }
