# RAG Pipeline

A Retrieval-Augmented Generation (RAG) pipeline that ingests PDF documents, generates embeddings, stores them in a vector database, and answers questions using an LLM with retrieved context.

## Architecture

```
PDF Files --> Loader --> Chunker --> Embeddings --> ChromaDB Vector Store
                                                         |
User Query --> Embed Query --> Retrieve Top-K Chunks --> LLM --> Answer
```

## Tech Stack

| Component | Technology |
|---|---|
| Document Loading | LangChain (PyPDFLoader, TextLoader) |
| Text Splitting | RecursiveCharacterTextSplitter |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector Store | ChromaDB |
| LLM | Groq (`llama-3.1-8b-instant`) |
| Framework | LangChain |

## Project Structure

```
RAG/
├── src/
│   ├── __init__.py          # Package exports
│   ├── loaders.py           # PDF and text file loaders
│   ├── chunker.py           # Text splitting into chunks
│   ├── embeddings.py        # Sentence transformer embeddings
│   ├── vector_store.py      # ChromaDB vector store management
│   ├── retriever.py         # Query-based document retrieval
│   └── rag_pipeline.py      # RAG functions (simple & enhanced)
├── notebook/
│   ├── document.ipynb       # Data ingestion exploration
│   ├── pdf_loader.ipynb     # Full pipeline prototype
│   └── data/
│       ├── pdf/             # Source PDF documents
│       └── text_files/      # Source text documents
├── main.py                  # CLI entry point
├── requirements.txt         # Python dependencies
├── pyproject.toml           # Project metadata
└── .gitignore
```

## Setup

### 1. Clone and install dependencies

```bash
git clone https://github.com/<your-username>/RAG.git
cd RAG
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

### 2. Configure API key

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Get a free API key from [Groq Console](https://console.groq.com/).

## Usage

### Ingest documents

Load PDFs, chunk them, generate embeddings, and store in the vector database:

```bash
python main.py ingest --pdf-dir ./notebook/data/pdf
```

**Options:**

| Flag | Default | Description |
|---|---|---|
| `--pdf-dir` | `./notebook/data/pdf` | Directory containing PDF files |
| `--chunk-size` | `1000` | Chunk size in characters |
| `--chunk-overlap` | `200` | Overlap between chunks |
| `--model` | `all-MiniLM-L6-v2` | Sentence transformer model |
| `--store-dir` | `./data/vector_store` | Vector store directory |

### Query (simple)

```bash
python main.py query "What is mean, median, and mode?"
```

### Query (enhanced — with sources and confidence)

```bash
python main.py query "What is mean, median, and mode?" --enhanced --show-context
```

**Options:**

| Flag | Default | Description |
|---|---|---|
| `--enhanced` | `false` | Return sources and confidence score |
| `--top-k` | `3` | Number of documents to retrieve |
| `--min-score` | `0.3` | Minimum score threshold |
| `--show-context` | `false` | Show retrieved context in output |
| `--llm-model` | `llama-3.1-8b-instant` | Groq LLM model |

## Pipeline Details

### Two RAG Modes

- **Simple RAG** (`rag_simple`) — Retrieves context and generates a direct answer.
- **Enhanced RAG** (`rag_enhanced`) — Returns the answer along with source documents, page numbers, confidence scores, and context previews.

### Example Output (Enhanced)

```
Answer: The mean is the average of all numbers...

Confidence Score: 0.8074

Sources:
  - MEAN MEDIAM MODE1 (1).pdf (page 1, score 0.8074)
  - MEAN MEDIAM MODE1 (1).pdf (page 0, score 0.9342)
```

## License

MIT
