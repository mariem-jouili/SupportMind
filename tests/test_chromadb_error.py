
from unittest.mock import patch

import pytest

from api.services import rag_service


def test_chromadb_unavailable():

    # Simuler une panne ChromaDB
    with patch.object(
        rag_service.collection,
        "query",
        side_effect=Exception("ChromaDB unavailable")
    ):

        # Vérifier que l'erreur est bien interceptée
        with pytest.raises(
            RuntimeError,
            match="Knowledge base retrieval is temporarily unavailable"
        ):

            rag_service.retrieve_articles(
                "My VPN keeps disconnecting.",
                top_k=3
            )
