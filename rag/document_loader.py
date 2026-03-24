import os
from langchain_community.document_loaders import PyPDFLoader

def load_documents(folder_path: str):
    documents = []
    for file in os.listdir(folder_path):
        if file.endswith(".pdf"):
            file_path = os.path.join(folder_path, file)
            loader = PyPDFLoader(file_path)
            documents.extend(loader.load())
    return documents
