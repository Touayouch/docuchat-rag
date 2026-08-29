# DocuChat RAG

Application de questions-réponses sur documents (PDF, Word, TXT), basée sur un pipeline RAG (retrieval-augmented generation) tournant entièrement en local avec Ollama.

Le projet est en cours de construction, module par module.

## Stack

- Parsing : PyMuPDF, python-docx
- Chunking : LangChain
- Embeddings : sentence-transformers (BAAI/bge-m3)
- Vectorstore : FAISS / ChromaDB
- Reranking : cross-encoder (sentence-transformers)
- LLM : Ollama (Mistral)
- Interface : Streamlit

## Installation

```
pip install -r requirements.txt
```

Un serveur Ollama local avec le modèle `mistral` est nécessaire pour la génération de réponses.
