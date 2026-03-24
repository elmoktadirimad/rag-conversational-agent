"""
Interface Streamlit de l'agent conversationnel RAG
"""

import streamlit as st

from rag.document_loader import load_documents
from rag.text_splitter import split_documents
from rag.vector_store import build_vector_store
from rag.rag_pipeline import run_rag



# -------- CONFIG PAGE --------
st.set_page_config(
    page_title="Agent Conversationnel d'Entreprise",
    page_icon="💬",
    layout="centered",
)

st.title("💬 Agent Conversationnel d'Entreprise")
st.caption("Posez vos questions sur l'entreprise (RH, IT, procédures, projets...).")


# -------- INITIALISATION RAG --------
@st.cache_resource
def init_rag():
    documents = load_documents("data/documents")
    document_chunks = split_documents(documents)
    vector_db = build_vector_store(document_chunks)
    return documents, document_chunks, vector_db


documents, document_chunks, vector_db = init_rag()

st.success(f"📄 {len(documents)} pages chargées")
st.info(f"🔹 {len(document_chunks)} segments indexés")
st.success("📚 Base vectorielle FAISS prête")


# -------- HISTORIQUE --------
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Bonjour 👋 Je suis votre agent conversationnel interne.\n\n"
                "Je réponds uniquement à partir des documents internes."
            ),
        }
    ]


# -------- AFFICHAGE --------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# -------- SAISIE --------
user_input = st.chat_input("Écrivez votre question ici...")


if user_input:
    st.session_state.messages.append(
        {"role": "user", "content": user_input}
    )

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("🔍 Recherche dans la base documentaire..."):
            answer = run_rag(user_input, vector_db)
            st.markdown(answer)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )
