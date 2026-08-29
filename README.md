# DocuChat RAG

Application de questions-réponses sur documents (PDF, Word, TXT). Les réponses sont générées uniquement à partir du contenu des documents fournis, avec les sources (fichier + page) citées à chaque réponse.

Le pipeline tourne entièrement en local : ingestion, chunking, embeddings, recherche vectorielle, reranking et génération via Ollama. Aucune clé API n'est nécessaire.

## Architecture

```
Documents (PDF / Word / TXT)
        |
   Ingestion (src/ingestion.py)
        |
   Chunking (src/chunking.py)
        |
   Embedding (src/embeddings.py)
        |
   Vectorstore (src/vectorstore.py)   <-- FAISS ou ChromaDB
        |
   [question utilisateur]
        |
   Retrieval (src/retriever.py)
        |
   Reranking (src/reranker.py)
        |
   Generation (src/generator.py)      <-- Ollama / Mistral
        |
   Reponse + sources
```

L'ensemble est orchestré par `src/pipeline.py` (`RAGPipeline`), utilisé par l'interface Streamlit dans `app.py`.

## Installation

```bash
pip install -r requirements.txt
```

Un serveur Ollama local est nécessaire pour la génération de réponses :

```bash
# https://ollama.ai
ollama pull mistral
```

## Lancement

```bash
streamlit run app.py
```

ou, via le Makefile :

```bash
make install   # installe les dependances
make run       # lance l'application
make test      # execute la suite de tests
```

## Utilisation

1. Uploadez un ou plusieurs documents (PDF, Word, TXT) dans la colonne de gauche.
2. Cliquez sur **Indexer les documents**. Les statistiques d'indexation (nombre de documents, nombre de chunks) s'affichent une fois terminé.
3. Posez votre question dans la colonne de droite.
4. La réponse s'affiche avec deux volets dépliables : les sources citées (fichier + page) et le contexte exact utilisé pour la génération.
5. Le bouton **Réinitialiser** vide l'index et repart de zéro.

## Configuration

Les paramètres par défaut sont définis dans `src/config.py` et peuvent être surchargés via un fichier `.env` (voir `.env.example`) ou directement en passant un dict à `RAGPipeline(config={...})`.

| Paramètre | Défaut | Description |
|---|---|---|
| `CHUNK_SIZE` | 512 | Taille cible d'un chunk (caractères) |
| `CHUNK_OVERLAP` | 50 | Chevauchement entre deux chunks consécutifs |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | Modèle d'embedding HuggingFace |
| `EMBEDDING_DEVICE` | `auto` | `auto`, `cpu`, `cuda` ou `mps` |
| `VECTORSTORE_BACKEND` | `faiss` | `faiss` ou `chroma` |
| `K_RETRIEVE` | 10 | Nombre de chunks récupérés avant reranking |
| `K_FINAL` | 3 | Nombre de chunks conservés après reranking |
| `USE_RERANKER` | `True` | Active ou non le cross-encoder de reranking |
| `LLM_MODEL` | `mistral` | Modèle Ollama utilisé pour la génération |
| `LLM_BASE_URL` | `http://localhost:11434` | URL du serveur Ollama |

## Tests

```bash
pytest tests/ -v
```

Les tests s'exécutent sans connexion internet ni GPU : l'embedding et le LLM sont mockés là où c'est nécessaire.

## Stack technique

| Composant | Outil |
|---|---|
| Parsing PDF | PyMuPDF |
| Parsing Word | python-docx |
| Chunking | LangChain (RecursiveCharacterTextSplitter) |
| Embeddings | sentence-transformers (BAAI/bge-m3) |
| Vectorstore | FAISS / ChromaDB |
| Reranking | cross-encoder (sentence-transformers) |
| Génération | Ollama (Mistral) |
| Interface | Streamlit |
