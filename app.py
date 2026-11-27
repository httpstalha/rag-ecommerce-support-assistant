"""Streamlit UI for the NovaMart RAG support assistant.

Run:  streamlit run app.py
"""
import streamlit as st

from src.rag.pipeline import RAGPipeline


@st.cache_resource
def get_pipeline() -> RAGPipeline:
    pipeline = RAGPipeline()
    pipeline.ensure_loaded()
    return pipeline


st.set_page_config(page_title="NovaMart Support Assistant", page_icon="🛍️")
st.title("🛍️ NovaMart Support Assistant")
st.caption(
    "Answers only from NovaMart's own policies and product documents — "
    "with citations. If it isn't in the docs, it says so."
)

pipeline = get_pipeline()

with st.sidebar:
    st.header("Knowledge base")
    if st.button("Re-ingest documents"):
        with st.spinner("Ingesting data/docs …"):
            result = pipeline.ingest()
        st.success(f"Indexed {result['chunks']} chunks from {result['documents']} documents")
        st.json(result)
    st.write(f"Embedder: `{pipeline.embedder.kind}`")
    st.write(f"Vector store: `{pipeline.store.backend if pipeline.store else '—'}`")

question = st.text_input(
    "Ask a question",
    placeholder="What is the return policy? Do you offer COD?",
)
if st.button("Ask", type="primary") and question.strip():
    with st.spinner("Searching NovaMart's documents …"):
        answer = pipeline.ask(question)
    st.subheader("Answer")
    st.write(answer.answer)
    st.caption(f"Provider: {answer.provider} · Embedder: {answer.embedder} · "
               f"Retrieved: {answer.retrieved_count}")
    if answer.citations:
        st.subheader("Sources")
        for citation in answer.citations:
            with st.expander(f"{citation.source} — score {citation.score}"):
                st.write(citation.snippet)
