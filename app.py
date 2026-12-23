
import streamlit as st
import requests
# Configuration de la page
st.set_page_config(
    page_title="SupportMind V2",
    page_icon="🧠",
    layout="centered"
)

# Titre de l'application
st.title("🧠 SupportMind V2")

st.subheader("AI-Powered IT Support Assistant")

st.write(
    "Describe your IT problem and receive "
    "AI-generated troubleshooting guidance "
    "based on the IT knowledge base."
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

                    st.success("Analysis completed!")

                    # Catégorie prédite par SVM
                    st.subheader("Detected Category")
                    st.info(result["predicted_category"])

                    # Résolution générée par Gemini
                    st.subheader("AI-Generated Resolution")
                    st.markdown(result["resolution"])

                    # Articles récupérés par ChromaDB
                    st.subheader("Retrieved Knowledge Articles")

                    for article in result["retrieved_articles"]:

                        with st.expander(
                            f"{article['article_id']} - "
                            f"{article['topic']}"
                        ):
                            st.write(
                                "Category:",
                                article["category"]
                            )
                            st.write(
                                "Distance:",
                                article["distance"]
                            )
                            st.text(article["content"])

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
