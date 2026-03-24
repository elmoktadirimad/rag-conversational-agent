"""
Module de récupération des documents pertinents
"""

def retrieve_documents(vectorstore, query, k=3):
    """
    Recherche les documents les plus pertinents
    """
    return vectorstore.similarity_search(query, k=k)
