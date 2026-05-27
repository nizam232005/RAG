"""ChromaDB vector store for document embeddings."""

import os
import uuid
from typing import Any, Dict, List

import numpy as np
import chromadb
from langchain_core.documents import Document


class VectorStore:
    """Manages document embeddings in a ChromaDB vector database."""

    def __init__(
        self,
        collection_name: str = "pdf_documents",
        persist_directory: str = "./data/vector_store",
    ):
        """Initialize the vector store.

        Args:
            collection_name: Name of the ChromaDB collection.
            persist_directory: Directory path for ChromaDB persistence.
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.client: chromadb.PersistentClient | None = None
        self.collection = None
        self._initialize()

    def _initialize(self) -> None:
        """Initialize the ChromaDB client and collection.

        BUG FIX: The original notebook (Cell 8) had this try block at class
        level instead of inside the method, causing 'self' to be undefined.
        """
        try:
            os.makedirs(self.persist_directory, exist_ok=True)

            self.client = chromadb.PersistentClient(
                path=self.persist_directory
            )

            self.collection = self.client.get_or_create_collection(
                name=self.collection_name
            )

            print(
                f"Vector store initialized with collection: "
                f"{self.collection_name}"
            )

            # count() can fail if the DB was created by a different
            # ChromaDB version — don't let that crash initialization.
            try:
                count = self.collection.count()
                print(f"Documents currently in collection: {count}")
            except Exception:
                print(
                    "Warning: Could not read existing collection count. "
                    "The vector store may have been created by a different "
                    "ChromaDB version. Delete the store directory and "
                    "re-ingest to fix this."
                )

        except Exception as e:
            print(f"Error initializing vector store: {e}")
            raise

    def add_documents(
        self,
        documents: List[Document],
        embeddings: np.ndarray,
    ) -> None:
        """Add documents and their embeddings to the vector store.

        BUG FIX: The original notebook had two versions — one expecting plain
        dicts (doc["text"]) and one expecting LangChain Documents
        (doc.page_content). This uses LangChain Documents consistently.

        Args:
            documents: List of LangChain Document objects.
            embeddings: Array of embeddings matching the documents.
        """
        if len(documents) != len(embeddings):
            raise ValueError(
                f"Document count ({len(documents)}) must match "
                f"embedding count ({len(embeddings)})."
            )

        print(f"Adding {len(documents)} documents to the vector store...")

        ids = []
        metadatas = []
        documents_texts = []
        embeddings_list = []

        for doc, embedding in zip(documents, embeddings):
            ids.append(str(uuid.uuid4()))
            metadatas.append(doc.metadata)
            documents_texts.append(doc.page_content)
            embeddings_list.append(embedding.tolist())

        self.collection.add(
            ids=ids,
            documents=documents_texts,
            metadatas=metadatas,
            embeddings=embeddings_list,
        )

        print("Documents added successfully.")
        print(f"Collection now contains {self.collection.count()} documents.")
