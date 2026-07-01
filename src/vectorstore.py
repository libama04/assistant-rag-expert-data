import os
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# 1. Configuration des chemins
DATA_PATH = "./data"
CHROMA_PATH = "./chroma_db"

print("🔄 Étape 1 : Chargement et découpage des PDF...")
# On récupère la logique d'ingestion d'hier
loader = PyPDFDirectoryLoader(DATA_PATH)
raw_documents = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(raw_documents)
print(f" {len(chunks)} morceaux de texte prêts à être vectorisés.")

# 2. Initialisation du modèle d'Embedding (Gratuit & Local)
print("\n Étape 2 : Initialisation du modèle d'Embedding local...")
# Ce modèle d'all-MiniLM-L6-v2 va tourner à 100% sur ton Mac sans clé API
embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# 3. Création et stockage dans ChromaDB
print("\n Étape 3 : Création de ChromaDB et indexation des vecteurs (patienter)...")
db = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings_model,
    persist_directory=CHROMA_PATH
)

print(f"🎉 Succès ! Ta base de données vectorielle a été créée dans '{CHROMA_PATH}'")
print("Ton assistant a officiellement ses premiers souvenirs mathématiques.")