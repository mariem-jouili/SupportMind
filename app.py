
import streamlit as st
import requests
# Configuration de la page
st.set_page_config(
    page_title="SupportMind V2",
    page_icon="🧠",
    layout="centered"
)

# En-tête principal
st.title("🧠 SupportMind V2")

st.markdown(
    "### Intelligent IT Support Assistant"
)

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

# Présentation de l'architecture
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


# Saisie du ticket
ticket = st.text_area(
    "Describe your IT problem",
    placeholder="Example: My VPN keeps disconnecting...",
    height=150
)


if st.button("Generate Resolution", type="primary"):

    if not ticket.strip():
        st.warning("Please describe your IT problem.")

    else:
        with st.spinner("Analyzing your IT problem..."):

            try:
                response = requests.post(
                    "http://127.0.0.1:8000/resolve",
                    json={"ticket": ticket.strip()},
                    timeout=120
                )

                if response.status_code == 200:

                    result = response.json()

                    # Affichage des résultats de l'analyse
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

                    for article in articles:
                        title = f"{article['article_id']} | {article['topic']}"

                        with st.expander(title):
                            st.write(f"**Category:** {article['category']}")
                            st.write(f"**Cosine distance:** {article['distance']:.4f}")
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

            except (ValueError, KeyError, TypeError):
                st.error(
                    "The API returned an unexpected response."
                )
