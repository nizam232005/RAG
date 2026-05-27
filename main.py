"""RAG Pipeline — CLI entry point.

Usage:
    # Ingest PDFs and build the vector store
    python main.py ingest --pdf-dir ./notebook/data/pdf

    # Query the RAG pipeline
    python main.py query "What is mean, median, and mode?"

    # Query with enhanced mode (shows sources + confidence)
    python main.py query "What is mean, median, and mode?" --enhanced
"""

import argparse
import os
import sys

from dotenv import load_dotenv

load_dotenv()


def cmd_ingest(args):
    """Ingest documents into the vector store."""
    from src.loaders import load_pdfs_from_directory
    from src.chunker import split_documents
    from src.embeddings import EmbeddingManager
    from src.vector_store import VectorStore

    # Load PDFs
    print(f"=== Loading PDFs from: {args.pdf_dir} ===\n")
    documents = load_pdfs_from_directory(args.pdf_dir)

    if not documents:
        print("No documents found. Exiting.")
        sys.exit(1)

    # Chunk
    print(f"\n=== Splitting into chunks (size={args.chunk_size}, overlap={args.chunk_overlap}) ===\n")
    chunks = split_documents(
        documents,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    # Embed
    print("\n=== Generating embeddings ===\n")
    embedding_manager = EmbeddingManager(model_name=args.model)
    texts = [chunk.page_content for chunk in chunks]
    embeddings = embedding_manager.generate_embeddings(texts)

    # Store
    print("\n=== Storing in vector database ===\n")
    vector_store = VectorStore(persist_directory=args.store_dir)
    vector_store.add_documents(chunks, embeddings)

    print("\nIngestion complete!")


def cmd_query(args):
    """Query the RAG pipeline."""
    from src.embeddings import EmbeddingManager
    from src.vector_store import VectorStore
    from src.retriever import RAGRetriever
    from src.rag_pipeline import rag_simple, rag_enhanced
    from langchain_groq import ChatGroq

    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        print("Error: GROQ_API_KEY not found in environment. Add it to .env")
        sys.exit(1)

    # Initialize components
    embedding_manager = EmbeddingManager(model_name=args.model)
    vector_store = VectorStore(persist_directory=args.store_dir)
    retriever = RAGRetriever(vector_store, embedding_manager)

    llm = ChatGroq(
        groq_api_key=groq_api_key,
        model_name=args.llm_model,
        temperature=0.1,
        max_tokens=1024,
    )

    query = args.query

    if args.enhanced:
        print(f"\n=== Enhanced RAG Query ===\n")
        result = rag_enhanced(
            query, retriever, llm,
            top_k=args.top_k,
            min_score=args.min_score,
            return_context=args.show_context,
        )
        print(f"\n{'='*60}")
        print(f"Answer: {result['answer']}")
        print(f"\nConfidence Score: {result['confidence_score']:.4f}")
        print(f"\nSources:")
        for src in result["sources"]:
            print(f"  - {src['source']} (page {src['page']}, score {src['score']:.4f})")
        if args.show_context and "context" in result:
            print(f"\nContext preview:\n{result['context'][:500]}...")
    else:
        print(f"\n=== Simple RAG Query ===\n")
        answer = rag_simple(query, retriever, llm, top_k=args.top_k)
        print(f"\n{'='*60}")
        print(f"Answer: {answer}")


def main():
    parser = argparse.ArgumentParser(
        description="RAG Pipeline — Ingest documents and query with LLM"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # --- ingest command ---
    ingest_parser = subparsers.add_parser("ingest", help="Ingest PDFs into vector store")
    ingest_parser.add_argument(
        "--pdf-dir", default="./notebook/data/pdf",
        help="Directory containing PDF files (default: ./notebook/data/pdf)"
    )
    ingest_parser.add_argument(
        "--chunk-size", type=int, default=1000,
        help="Chunk size in characters (default: 1000)"
    )
    ingest_parser.add_argument(
        "--chunk-overlap", type=int, default=200,
        help="Chunk overlap in characters (default: 200)"
    )
    ingest_parser.add_argument(
        "--model", default="all-MiniLM-L6-v2",
        help="Sentence transformer model (default: all-MiniLM-L6-v2)"
    )
    ingest_parser.add_argument(
        "--store-dir", default="./data/vector_store",
        help="Vector store directory (default: ./data/vector_store)"
    )

    # --- query command ---
    query_parser = subparsers.add_parser("query", help="Query the RAG pipeline")
    query_parser.add_argument("query", help="Your question")
    query_parser.add_argument(
        "--enhanced", action="store_true",
        help="Use enhanced RAG (returns sources & confidence)"
    )
    query_parser.add_argument(
        "--top-k", type=int, default=3,
        help="Number of documents to retrieve (default: 3)"
    )
    query_parser.add_argument(
        "--min-score", type=float, default=0.3,
        help="Minimum score threshold (default: 0.3)"
    )
    query_parser.add_argument(
        "--show-context", action="store_true",
        help="Show the full retrieved context"
    )
    query_parser.add_argument(
        "--model", default="all-MiniLM-L6-v2",
        help="Sentence transformer model (default: all-MiniLM-L6-v2)"
    )
    query_parser.add_argument(
        "--llm-model", default="llama-3.1-8b-instant",
        help="Groq LLM model name (default: llama-3.1-8b-instant)"
    )
    query_parser.add_argument(
        "--store-dir", default="./data/vector_store",
        help="Vector store directory (default: ./data/vector_store)"
    )

    args = parser.parse_args()

    if args.command == "ingest":
        cmd_ingest(args)
    elif args.command == "query":
        cmd_query(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
