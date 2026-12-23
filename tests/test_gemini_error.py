
from unittest.mock import patch
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_gemini_unavailable():

    # Simuler une erreur du service Gemini
    with patch(
        "api.main.generate_resolution",
        side_effect=RuntimeError(
            "Gemini service is temporarily unavailable."
        )
    ):

        response = client.post(
            "/resolve",
            json={
                "ticket": "My VPN keeps disconnecting."
            }
        )

    # Vérifier le code HTTP
    assert response.status_code == 503

    # Vérifier le message retourné
    assert response.json() == {
        "detail": (
            "IT resolution service is temporarily unavailable."
        )
    }
