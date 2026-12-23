
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY api/ ./api/
COPY models/svm_classifier.joblib ./models/svm_classifier.joblib
COPY models/tfidf_vectorizer.joblib ./models/tfidf_vectorizer.joblib
COPY data/processed/chroma_db/ ./data/processed/chroma_db/

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
