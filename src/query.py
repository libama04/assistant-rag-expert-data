from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# 1. Configuration des chemins et du modèle
CHROMA_PATH = "./chroma_db"
embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# 2. Connexion à la base de données vectorielle existante
print(" Connexion à ChromaDB...")
db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings_model)

# 3. Définition de la question de test
query = "Qu'est-ce que le surapprentissage (overfitting) et comment l'éviter ?"

print(f"\n Recherche sémantique pour : '{query}'")
print("-" * 50)

# 4. Recherche des 3 morceaux de texte les plus pertinents (k=3)
results = db.similarity_search_with_score(query, k=3)

# 5. Affichage des résultats trouvés
for i, (doc, score) in enumerate(results, 1):
    print(f"\n Extrait #{i} (Score de distance : {score:.4f}) :")
    print(f"Source : {doc.metadata.get('source', 'Inconnue')} - Page {doc.metadata.get('page', '?')}")
    print(f"Contenu : {doc.page_content.strip()}")
    print("-" * 50)