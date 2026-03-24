"""
Pipeline RAG : récupération + génération optimisée via Ollama
"""

from rag.retriever import retrieve_documents
from rag.llm import get_llm


def run_rag(question, vector_store):
    """
    Exécute le pipeline RAG (rapide et fiable)
    """

    # 1️⃣ Récupération des documents (top-k)
    docs = retrieve_documents(vector_store, question, k=3)

    if not docs:
        return "Je ne sais pas. Aucun document pertinent trouvé."

    # 2️⃣ Contexte réduit (performance ++)
    context = "\n\n".join(
        doc.page_content[:400] for doc in docs
    )

    # 3️⃣ Prompt court et strict (anti-hallucination)
    prompt = f"""
Tu es un assistant conversationnel d'entreprise.

Réponds UNIQUEMENT à partir du contexte ci-dessous.
Si la réponse n'est pas dans le contexte, réponds exactement :
"Je ne sais pas."

CONTEXTE :
{context}

QUESTION :
{question}
"""

    try:
        llm = get_llm()

        # ✅ Appel LangChain correct et rapide
        response = llm.invoke(prompt)

        return response

    except Exception as e:
        return f"Erreur lors de la génération : {e}"
