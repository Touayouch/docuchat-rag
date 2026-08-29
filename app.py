import logging
from pathlib import Path

import streamlit as st

from src.pipeline import RAGPipeline

logging.basicConfig(level=logging.INFO)

st.set_page_config(page_title="DocuChat RAG", layout="wide")

if "pipeline" not in st.session_state:
    st.session_state.pipeline = None
if "stats" not in st.session_state:
    st.session_state.stats = None

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def get_pipeline() -> RAGPipeline:
    if st.session_state.pipeline is None:
        st.session_state.pipeline = RAGPipeline()
    return st.session_state.pipeline


st.title("DocuChat RAG")

col_left, col_right = st.columns([3, 7])

with col_left:
    st.header("Documents")

    uploaded_files = st.file_uploader(
        "Uploader des documents",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )

    if st.button("Indexer les documents"):
        if not uploaded_files:
            st.warning("Aucun fichier selectionne.")
        else:
            with st.spinner("Indexation en cours..."):
                try:
                    paths = []
                    for uploaded in uploaded_files:
                        dest = UPLOAD_DIR / uploaded.name
                        dest.write_bytes(uploaded.getvalue())
                        paths.append(str(dest))

                    pipeline = get_pipeline()
                    st.session_state.stats = pipeline.index_documents(paths)
                except Exception as exc:
                    st.error(f"Echec de l'indexation : {exc}")

    pipeline = st.session_state.pipeline
    status = "pret" if pipeline and pipeline.is_ready else "en attente de documents"
    st.write(f"Statut : {status}")

    if st.session_state.stats:
        st.metric("Documents indexes", st.session_state.stats["nb_documents"])
        st.metric("Chunks indexes", st.session_state.stats["nb_chunks"])

    if st.button("Reinitialiser"):
        if st.session_state.pipeline:
            st.session_state.pipeline.reset()
        st.session_state.pipeline = None
        st.session_state.stats = None
        st.rerun()

with col_right:
    st.header("Question")

    question = st.text_input("Posez votre question sur les documents indexes")

    if question:
        pipeline = st.session_state.pipeline
        if pipeline is None or not pipeline.is_ready:
            st.warning("Indexez d'abord au moins un document.")
        else:
            try:
                result = pipeline.query(question)
            except Exception as exc:
                st.error(f"Echec de la generation : {exc}")
            else:
                with st.container():
                    st.write(result["answer"])

                    with st.expander("Voir les sources"):
                        for source in result["sources"]:
                            st.write(f"{source['source']} - page {source['page']}")

                    with st.expander("Voir le contexte utilise"):
                        for chunk in result["context_used"]:
                            st.text(chunk)
