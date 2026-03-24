# RAG Conversational Agent

## Overview
This project is a conversational AI system based on Retrieval-Augmented Generation (RAG).  
It allows users to ask questions and receive answers based only on internal company documents.

## Architecture
User → Streamlit UI → RAG Pipeline → FAISS Vector Database → LLM → Response

## Features
- Document indexing
- Semantic search with embeddings
- FAISS vector database
- LLM response generation
- Streamlit user interface

## Tech Stack
- Python
- LangChain
- FAISS
- Ollama / LLM
- Streamlit

## How to Run
```bash
pip install -r requirements.txt
streamlit run app.py