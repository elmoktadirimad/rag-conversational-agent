"""
Module de gestion du modèle LLM via Ollama
Optimisé pour la rapidité
"""

from langchain_community.llms.ollama import Ollama


def get_llm():
    """
    Initialise et retourne le modèle Ollama (Mistral)
    """
    return Ollama(
        model="mistral",
        temperature=0.0,   # plus rapide et plus factuel
        num_ctx=2048       # limite de contexte pour accélérer
    )
