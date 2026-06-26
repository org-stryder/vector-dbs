from functools import lru_cache
from typing import List

from sentence_transformers import SentenceTransformer

from config import DEFAULT_EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def embed_texts(texts: List[str], model_name: str = DEFAULT_EMBEDDING_MODEL) -> List[List[float]]:
    model = get_embedding_model(model_name)
    vectors = model.encode(texts, normalize_embeddings=True)
    return vectors.tolist()


def embed_query(text: str, model_name: str = DEFAULT_EMBEDDING_MODEL) -> List[float]:
    return embed_texts([text], model_name=model_name)[0]
