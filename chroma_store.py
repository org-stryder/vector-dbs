from datetime import datetime
from typing import Any, Dict, List, Optional

import chromadb

from config import DEFAULT_COLLECTION_NAME, PERSIST_DIR
from embeddings import embed_query, embed_texts


class ChromaVectorStore:
    def __init__(self, collection_name: str = DEFAULT_COLLECTION_NAME):
        self.client = chromadb.PersistentClient(path=str(PERSIST_DIR))
        self.collection = self.client.get_or_create_collection(name=collection_name)
        self.query_log: List[Dict[str, Any]] = []

    def add_texts(
        self,
        texts: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None,
        model_name: str = "all-MiniLM-L6-v2",
    ) -> List[str]:
        clean_texts = [text.strip() for text in texts if text.strip()]
        if not clean_texts:
            return []

        embeddings = embed_texts(clean_texts, model_name=model_name)
        final_ids = ids or [f"doc_{self.collection.count() + index + 1}" for index in range(len(clean_texts))]
        add_kwargs = {
            "ids": final_ids,
            "documents": clean_texts,
            "embeddings": embeddings,
        }
        if metadatas and any(metadata for metadata in metadatas):
            add_kwargs["metadatas"] = metadatas
        self.collection.add(**add_kwargs)
        return final_ids

    def query(self, text: str, top_k: int = 5, model_name: str = "all-MiniLM-L6-v2") -> Dict[str, Any]:
        query_embedding = embed_query(text, model_name=model_name)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        
        # Log the query
        self.query_log.append({
            "timestamp": datetime.now().isoformat(),
            "query": text,
            "top_k": top_k,
            "model_name": model_name,
            "results_count": len(results.get("documents", [[]])[0]),
            "distances": results.get("distances", [[]])[0] if results.get("distances") else []
        })
        
        return results

    def list_documents(self) -> Dict[str, Any]:
        return self.collection.get(include=["documents", "metadatas"])

    def count(self) -> int:
        return self.collection.count()

    def reset(self) -> None:
        self.client.delete_collection(name=self.collection.name)
        self.collection = self.client.get_or_create_collection(name=self.collection.name)
