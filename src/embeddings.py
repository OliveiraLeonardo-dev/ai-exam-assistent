from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_model():
    return SentenceTransformer(MODEL_NAME)


def generate_embeddings(chunks, model):
    return model.encode(
        chunks,
        normalize_embeddings=True,
        show_progress_bar=True
    )