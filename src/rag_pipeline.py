"""RAG pipeline functions — simple and enhanced variants."""

from typing import Any, Dict, List, Optional

from langchain_groq import ChatGroq

from src.retriever import RAGRetriever


def rag_simple(
    query: str,
    retriever: RAGRetriever,
    llm: ChatGroq,
    top_k: int = 3,
) -> str:
    """Simple RAG: retrieve context and generate an answer.

    BUG FIX: The original notebook had a broken string literal instead of
    an actual .join() call, and used doc['content'] instead of doc['text'].

    Args:
        query: User question.
        retriever: RAGRetriever instance.
        llm: ChatGroq LLM instance.
        top_k: Number of documents to retrieve.

    Returns:
        Generated answer string.
    """
    # Retrieve relevant documents
    results = retriever.retrieve(query, top_k=top_k)

    # Build context from retrieved documents
    if results:
        context = "\n\n".join([doc["text"] for doc in results])
    else:
        context = "No relevant documents found."

    # Generate answer using LLM
    prompt = f"""Answer the question based on the following context.

Context:
{context}

Question: {query}

Answer:"""

    response = llm.invoke(prompt)
    return response.content


def rag_enhanced(
    query: str,
    retriever: RAGRetriever,
    llm: ChatGroq,
    top_k: int = 5,
    min_score: float = 0.3,
    return_context: bool = False,
) -> Dict[str, Any]:
    """Enhanced RAG with sources, confidence scores, and optional context.

    BUG FIX: The original notebook defined this function twice in the same
    cell. The first version used doc['content'] and doc['similarity_score']
    (non-existent keys). Merged into a single correct version.

    Args:
        query: User question.
        retriever: RAGRetriever instance.
        llm: ChatGroq LLM instance.
        top_k: Number of documents to retrieve.
        min_score: Minimum score threshold for retrieval.
        return_context: Whether to include full context in output.

    Returns:
        Dict with keys: answer, sources, confidence_score, and
        optionally context.
    """
    results = retriever.retrieve(query, top_k=top_k, score_threshold=min_score)

    if not results:
        return {
            "answer": "No relevant documents found.",
            "sources": [],
            "confidence_score": 0.0,
        }

    # Build context
    context = "\n\n".join([doc["text"] for doc in results])

    # Build source metadata
    sources = [
        {
            "source": doc["metadata"].get(
                "source_file", doc["metadata"].get("source", "unknown")
            ),
            "page": doc["metadata"].get("page", "unknown"),
            "score": doc["score"],
            "preview": doc["text"][:300] + "...",
        }
        for doc in results
    ]

    confidence = max(doc["score"] for doc in results)

    # Generate answer
    prompt = f"""Answer the question based on the following context.

Context:
{context}

Question: {query}

Answer:"""

    response = llm.invoke(prompt)

    output: Dict[str, Any] = {
        "answer": response.content,
        "sources": sources,
        "confidence_score": confidence,
    }

    if return_context:
        output["context"] = context

    return output
