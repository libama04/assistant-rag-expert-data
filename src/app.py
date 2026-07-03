import os
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# 1. Configuration de la clé API Groq
# On ne met plus la clé en clair ici, elle sera lue depuis l'environnement
if "GROQ_API_KEY" not in os.environ:
    print("⚠️ Attention : La variable d'environnement GROQ_API_KEY n'est pas définie.")

CHROMA_PATH = "./chroma_db"

print(" Initialisation de l'Expert Data IA...")

# 2. Connexion à ChromaDB
embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings_model)

# 3. Initialisation du LLM de Groq (Llama 3.1)
llm = ChatGroq(model_name="llama-3.1-8b-instant", temperature=0.2)

# 4. Question de test
query = "Qu'est-ce que l'erreur empirique minimale et pourquoi fait-elle de mauvaises prédictions ?"
print(f"\n🔍 Étape 1 : Recherche des documents pertinents pour : '{query}'")

# Récupération manuelle des 3 meilleurs blocs
docs = db.similarity_search(query, k=3)

# Assemblage du contexte textuel
context_text = "\n\n---\n\n".join([doc.page_content for doc in docs])
print(f" Contextes extraits de ChromaDB ({len(docs)} extraits transmis au LLM).")

# 5. Création du Prompt final avec le contexte injecté
template = """Tu es un assistant pédagogique expert en Data Science et Intelligence Artificielle.
Utilise exclusivement les extraits de cours fournis ci-dessous pour répondre à la question de l'utilisateur.
Si tu ne trouves pas la réponse directement dans les documents, dis simplement que tu ne sais pas, n'invente rien.

Documents de référence :
{context}

Question de l'utilisateur : {question}

Réponse claire et structurée en français :"""

prompt = ChatPromptTemplate.from_template(template)
final_prompt = prompt.format(context=context_text, question=query)

# 6. Génération de la réponse
print("\n Étape 2 : Génération de la réponse par le LLM...")
print("-" * 50)

response = llm.invoke(final_prompt)

print(f"\nAssistant : {response.content}")
print("-" * 50)