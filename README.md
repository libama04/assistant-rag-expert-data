# Assistant RAG — questions-réponses sur la documentation data science

Assistant qui répond à des questions techniques sur la data science et l'IA (pandas, machine learning…) **uniquement à partir d'une documentation de référence**. Il retrouve les passages pertinents par recherche sémantique, puis les transmet à un LLM qui rédige la réponse sans inventer.

Projet personnel réalisé à l'été 2026, en amont de ma rentrée en majeure **Data & IA** à l'ECE Paris.

## Architecture

```mermaid
flowchart LR
    A["PDF de référence<br/>dossier data/"] --> B["Découpage<br/>segments de 500 caractères<br/>chevauchement de 50"]
    B --> C["Vectorisation en local<br/>all-MiniLM-L6-v2"]
    C --> D[("ChromaDB<br/>base vectorielle persistée")]
    Q["Question"] --> E["Recherche sémantique<br/>3 passages les plus proches"]
    D --> E
    E --> F["Prompt avec le contexte<br/>répondre uniquement à partir des extraits"]
    F --> G["Llama 3.1 8B<br/>via l'API Groq"]
    G --> R["Réponse en français"]
```

## En chiffres

- 271 pages de documentation chargées et découpées en 1 410 segments.
- Embeddings calculés en local avec sentence-transformers, sans clé API.
- Réponse générée par Llama 3.1 8B (température 0,2) à partir des 3 passages les plus proches. Si l'information n'est pas dans les extraits, le modèle doit répondre qu'il ne sait pas.

## Stack

Python · LangChain · ChromaDB · Hugging Face (sentence-transformers) · Groq (Llama 3.1)

## Structure du dépôt

| Fichier | Rôle |
|---|---|
| `src/ingest.py` | Charge les PDF de `data/` et les découpe en segments (aperçu du résultat) |
| `src/vectorstore.py` | Découpe, vectorise et indexe les segments dans `chroma_db/` |
| `src/query.py` | Teste la recherche sémantique : 3 extraits avec leur score, leur source et leur page |
| `src/app.py` | Pipeline complet : recherche des passages, construction du prompt, réponse du LLM |

## Lancer le projet

Depuis la racine du dépôt :

```bash
python -m venv .venv && source .venv/bin/activate
pip install langchain-community langchain-text-splitters langchain-groq chromadb sentence-transformers pypdf

mkdir -p data                  # placer les PDF de référence dans data/
python src/vectorstore.py      # construit la base vectorielle chroma_db/
python src/query.py            # vérifie la recherche sémantique

export GROQ_API_KEY="..."      # clé gratuite sur console.groq.com
python src/app.py              # répond à la question définie dans le script
```

Les PDF (`data/`) et la base vectorielle (`chroma_db/`) ne sont pas versionnés : la base se reconstruit en une commande.

## Journal de bord

- **Jour 1 :** structure du projet et choix des sources (fiches de référence).
- **Jour 2 :** chargement et découpage de 271 pages en 1 410 segments avec LangChain.
- **Jour 3 :** vectorisation avec Hugging Face et persistance dans ChromaDB.
- **Jours 4 et 5 :** recherche sémantique et génération des réponses avec Llama 3.1 via Groq.

## Pistes d'amélioration

- Mesurer la qualité des réponses sur un jeu de questions de référence (bonnes réponses, fidélité aux sources).
- Citer la source et la page de chaque passage dans la réponse.
- Ajouter une interface web (Streamlit) et une réindexation incrémentale des nouveaux documents.
