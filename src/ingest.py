import os
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def main():
    data_path = "./data"
    print(f"Chargement des PDF depuis le dossier : {data_path}...")
    
    loader = PyPDFDirectoryLoader(data_path)
    documents = loader.load()
    print(f"{len(documents)} pages chargées avec succès.")

    print("Découpage du texte en morceaux (chunks)...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,       
        chunk_overlap=50      
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f"Nombre total de morceaux créés : {len(chunks)}")

    if len(chunks) > 0:
        print("\n Aperçu du premier morceau :")
        print("-" * 40)
        print(chunks[0].page_content)
        print("-" * 40)

if __name__ == "__main__":
    main()