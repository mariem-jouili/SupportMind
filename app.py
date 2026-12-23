
import os
import streamlit as st
import requests


# ============================================================
# 1. CONFIGURATION
# ============================================================

# Adresse de FastAPI :
# En local : http://127.0.0.1:8000
# Dans Docker : http://backend:8000
API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

st.set_page_config(
    page_title="SupportMind V2",
    page_icon="🧠",
    layout="centered"
)


# ============================================================
# 2. EN-TÊTE PRINCIPAL
# ============================================================

st.title("🧠 SupportMind V2")

st.markdown("### Intelligent IT Support Assistant")

st.write(
    "Describe your IT issue and receive "
    "AI-powered troubleshooting recommendations "
    "grounded in our IT knowledge base."
)

st.caption(
    "Automated ticket classification • "
    "Semantic document retrieval • "
    "AI-generated resolutions"
)

st.divider()


# ============================================================
# 3. PRÉSENTATION DE L'ARCHITECTURE
# ============================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="IT Categories",
        value="6"
    )

with col2:
    st.metric(
        label="Knowledge Articles",
        value="48"
    )

with col3:
    st.metric(
        label="Retrieval Method",
        value="RAG"
    )

st.divider()


# ============================================================
# 4. SAISIE DU TICKET
# ============================================================

ticket = st.text_area(
    "Describe your IT problem",
    placeholder="Example: My VPN keeps disconnecting...",
    height=150,
    max_chars=2000
)


# ============================================================
# 5. ANALYSE DU TICKET ET GÉNÉRATION RAG
# ============================================================

if st.button("Generate Resolution", type="primary"):

    if not ticket.strip():
        st.warning("Please describe your IT problem.")

    else:
        with st.spinner("Analyzing your IT problem..."):

            try:
                # Appel du backend FastAPI
                response = requests.post(
                    f"{API_URL}/resolve",
                    json={"ticket": ticket.strip()},
                    timeout=120
                )

                if response.status_code == 200:

                    result = response.json()

                    st.success("Analysis completed successfully!")

                    # Catégorie prédite par SVM
                    st.subheader("🏷️ Detected Category")
                    st.info(result["predicted_category"])

                    # Résolution générée par Gemini
                    st.subheader("🤖 AI-Generated Resolution")
                    st.markdown(result["resolution"])

                    st.divider()

                    # Articles récupérés par ChromaDB
                    st.subheader("📚 Retrieved Knowledge Articles")

                    articles = result.get("retrieved_articles", [])

                    if not articles:
                        st.info("No knowledge articles were retrieved.")

                    for article in articles:
                        title = (
                            f"{article['article_id']} | "
                            f"{article['topic']}"
                        )

                        with st.expander(title):
                            st.write(
                                f"**Category:** {article['category']}"
                            )
                            st.write(
                                f"**Cosine distance:** "
                                f"{article['distance']:.4f}"
                            )
                            st.markdown("**Article content:**")
                            st.text(article["content"])

                    st.caption(
                        "SupportMind V2 | TF-IDF + SVM | "
                        "ChromaDB | Gemini"
                    )

                elif response.status_code == 422:
                    st.error("Invalid ticket description.")

                elif response.status_code == 503:
                    st.error(
                        "The IT resolution service is "
                        "temporarily unavailable."
                    )

                else:
                    st.error(
                        f"API error: HTTP {response.status_code}"
                    )

            except requests.exceptions.Timeout:
                st.error(
                    "The request took too long. Please try again."
                )

            except requests.exceptions.ConnectionError:
                st.error(
                    "Cannot connect to FastAPI. "
                    "Please check that the backend is running."
                )

            except requests.exceptions.RequestException:
                st.error(
                    "An unexpected network error occurred."
                )

            except (ValueError, KeyError, TypeError):
                st.error(
                    "The API returned an unexpected response."
                )
