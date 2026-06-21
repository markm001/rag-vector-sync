# RAG Vector Store Sync

A lightweight Python library for building and maintaining a local Chroma vector database from a directory of text documents.

The library automatically:

* Loads documents from a knowledge directory
* Splits documents into chunks
* Generates embeddings using Ollama
* Creates and persists a Chroma vector store
* Detects modified files using SHA256 hashing
* Synchronizes only changed documents
* Maintains metadata for incremental updates

The resulting vector store can be consumed by any Retrieval-Augmented Generation (RAG) application, chatbot, agent, or custom LangChain workflow.

---

# Features

* Incremental vector store updates
* SHA256 file change detection
* Chroma vector database integration
* Ollama embedding support
* Config-driven setup
* Automatic metadata persistence
* Separation of indexing and chat application logic

---

# Project Structure

```text
.
│   config.json
│   main.py
│   README.md
│   requirements.txt
│   structure.txt
│
├── hashing
│   ├── file_hasher.py
│   └── repository.py
│
├── interactions
│   └── confirm_interactions.py
│
├── loader
│   ├── config_loader.py
│   └── document_loader.py
│
├── model
│   └── model.py
│
├── services
│   └── vector_store_manager.py
│
└── store
    ├── synchronizer.py
    └── vector_store.py
```

---

# Installation

Clone the repository:

```bash
git clone https://github.com/markm001/rag-vector-sync.git
cd rag-vector-sync
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# Requirements

```text
langchain_chroma==1.1.0
langchain_community==0.4.2
langchain_core==1.4.8
langchain_ollama==1.1.0
langchain_text_splitters==1.1.2
SQLAlchemy==2.0.51
```

---

# Ollama Setup

Install Ollama and pull the embedding model:

```bash
ollama pull nomic-embed-text
```

---

# Configuration

Create a `config.json` file:

```json
{
  "database_directory": "db",
  "knowledge_directory": "knowledge",
  "metadata_file": "metadata.json",
  "chunk_size": 100,
  "chunk_overlap": 0,
  "model": "nomic-embed-text",
  "temperature": 0.0
}
```

## Configuration Fields

| Field               | Description                                |
| ------------------- | ------------------------------------------ |
| database_directory  | Chroma persistence directory               |
| knowledge_directory | Directory containing source text documents |
| metadata_file       | File used to store SHA256 hashes           |

---

# Supported Documents

Currently the library loads:

```text
*.txt
```

files located in the configured knowledge directory.

Example:

```text
knowledge/
├── study_notes.txt
├── quotes.txt
└── information.txt
```

---

# Running the Indexer

Build or update the vector store:

```bash
python main.py
```

On first run:

```text
Building vector database...
Vector database created.
```

When files change:

```text
Detected modified files:
  - architecture.txt

Rebuild vector store? (y/n):
```

Only changed documents are re-indexed.

---

# Using the Vector Store in a RAG Application

This project intentionally focuses only on:

* Document ingestion
* Embeddings
* Vector storage
* Synchronization

Prompting and LLM interaction should be implemented by the consuming application.

Example:

```python
from loader.config_loader import ConfigLoader
from services.vector_store_manager_initialiser import VectorStoreManagerInitialiser

configuration = ConfigLoader.load("path/to/config.json")

manager = VectorStoreManagerInitialiser.create(configuration)

manager.load()
```

Retrieve relevant documents in your application:

```python
results = vectorstore.similarity_search(
    "What is langchain?"
)
```

Build context:

```python
context = "\n".join(
    doc.page_content
    for doc in results
)
```

Use the context in any LangChain chain, agent, or prompt template.

---

# Example Chat Application

```python
while True:
    question = input("Ask a question: ")

    if question == "exit":
        break

    results = vectorstore.similarity_search(
        question
    )

    context = "\n".join(
        doc.page_content
        for doc in results
    )

    response = chain.invoke({
        "question": question,
        "context": context,
    })

    print(response)
```

The chat application remains completely independent from the indexing library.

---

# How Synchronization Works

1. Documents are loaded from the knowledge directory.
2. Each file receives a SHA256 hash.
3. Hashes are compared against stored metadata.
4. Changed files are detected.
5. Existing chunks for modified files are removed.
6. Updated chunks are added to the vector store.
7. Metadata is updated.

This avoids rebuilding the entire database for every change.

---

# Design Goals

* Keep indexing separate from prompting
* Support local-first RAG workflows
* Minimize unnecessary re-embedding

---

# Future Improvements

Potential future enhancements:

* PDF and Markdown support
* Automatic synchronization policies
* Non-interactive rebuild mode
* Packaging for PyPI
* Additional vector store backends

---
