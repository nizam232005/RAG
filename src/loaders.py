"""Document loaders for PDF and text files."""

import os
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader


def load_pdfs_from_directory(directory_path: str) -> List[Document]:
    """Process all PDFs in a directory and load them as LangChain Documents.

    Args:
        directory_path: Path to directory containing PDF files.

    Returns:
        List of LangChain Document objects with metadata.
    """
    all_documents = []
    pdf_dir = Path(directory_path)

    if not pdf_dir.exists():
        print(f"Directory not found: {directory_path}")
        return all_documents

    # Find all PDF files recursively
    pdf_files = list(pdf_dir.glob("**/*.pdf"))
    print(f"Found {len(pdf_files)} PDF files in {directory_path}")

    for pdf_file in pdf_files:
        print(f"\nProcessing file: {pdf_file.name}")
        try:
            loader = PyPDFLoader(str(pdf_file))
            documents = loader.load()

            # Add source information to metadata
            for doc in documents:
                doc.metadata["source_file"] = pdf_file.name
                doc.metadata["file_type"] = "pdf"

            all_documents.extend(documents)
            print(f"Loaded {len(documents)} pages from {pdf_file.name}")

        except Exception as e:
            print(f"Error loading {pdf_file.name}: {e}")

    print(f"\nTotal documents loaded: {len(all_documents)}")
    return all_documents


def load_text_files(directory_path: str) -> List[Document]:
    """Load all .txt files from a directory as LangChain Documents.

    Args:
        directory_path: Path to directory containing text files.

    Returns:
        List of LangChain Document objects.
    """
    text_dir = Path(directory_path)

    if not text_dir.exists():
        print(f"Directory not found: {directory_path}")
        return []

    directory_loader = DirectoryLoader(
        str(text_dir),
        glob="*.txt",
        show_progress=False,
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documents = directory_loader.load()
    print(f"Loaded {len(documents)} text documents from {directory_path}")
    return documents
