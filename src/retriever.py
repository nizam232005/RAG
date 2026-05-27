"""Query-based retrieval from the vector store."""

from typing import Any, Dict, List

from src.embeddings import EmbeddingManager
from src.vector_store import VectorStore


class RAGRetriever:
    """Handles query-based retrieval from the vector store."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_manager: EmbeddingManager,
    ):
        """Initialize the retriever.

        Args:
            vector_store: VectorStore instance to search.
            embedding_manager: EmbeddingManager for query embedding.
        """
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.0,
    ) -> List[Dict[str, Any]]:
        """Retrieve relevant documents for a query.

        Args:
            query: The search query string.
            top_k: Number of top results to return.
            score_threshold: Minimum distance score to include a result.

        Returns:
            List of dicts with keys: id, text, metadata, score, rank.
        """
        print(f"Retrieving documents for query: '{query}'")
        print(f"top_k: {top_k}, score_threshold: {score_threshold}")

        # Generate query embedding
        query_embedding = self.embedding_manager.generate_embeddings([query])[0]

        # Search vector store
        results = self.vector_store.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
        )

        retrieved_docs = []

        if results["documents"] and results["documents"][0]:
            documents = results["documents"][0]
            metadatas = results["metadatas"][0]
            distances = results["distances"][0]
            ids = results["ids"][0]

            for i, (doc, meta, dist, doc_id) in enumerate(
                zip(documents, metadatas, distances, ids)
            ):
                # Smaller distance = better match
                if dist >= score_threshold:
                    retrieved_docs.append({
                        "id": doc_id,
                        "text": doc,
                        "metadata": meta,
                        "score": dist,
                        "rank": i + 1,
                    })
                    print(
                        f"  [{i+1}] distance={dist:.4f}  "
                        f"source={meta.get('source_file', meta.get('source', '?'))}"
                    )
        else:
            print("No documents found.")

        return retrieved_docs
