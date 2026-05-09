import chromadb
from chromadb.utils import embedding_functions
from ingest import process_document # Reuse your successful ingestion logic

def build_vector_store(pdf_path, db_dir="./medical_db"):
    # 1. Initialize ChromaDB (Persistent storage on your hard drive)
    client = chromadb.PersistentClient(path=db_dir)
    
    # 2. Set up Embedding Function (Small & fast for CPU)
    # This simulates the 'text-embedding-ada-002' model in Azure
    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    
    # 3. Create or Get Collection
    collection = client.get_or_create_collection(
        name="acne_guidelines", 
        embedding_function=emb_fn
    )
    
    # 4. Get chunks from your previous step
    chunks = process_document(pdf_path)
    
    # 5. Add to Vector DB
    # We create unique IDs based on the index
    ids = [f"id_{i}" for i in range(len(chunks))]
    collection.add(documents=chunks, ids=ids)
    
    print(f"[+] Successfully indexed {len(chunks)} chunks into {db_dir}")
    return collection

if __name__ == "__main__":
    build_vector_store("./data/acne_guidelines.pdf")
