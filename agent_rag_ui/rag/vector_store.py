"""
Gestion de la base vectorielle FAISS
"""

from langchain_community.vectorstores import FAISS
from rag.embeddings import get_embeddings


def build_vector_store(chunks):
    """
    Construit la base vectorielle FAISS à partir des chunks
    """
    embeddings = get_embeddings()
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store
