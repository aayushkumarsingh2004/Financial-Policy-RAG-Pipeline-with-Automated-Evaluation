import os
import time
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from pinecone import Pinecone, ServerlessSpec

# 1. Load the secret keys from the .env file
load_dotenv()

google_key = os.getenv("GOOGLE_API_KEY")
pinecone_key = os.getenv("PINECONE_API_KEY")

if google_key and pinecone_key:
    print("✅ Success! API Keys loaded safely.")
else:
    print("❌ Uh oh, couldn't find the keys.")

# 2. Read our financial policy document
file_path = "data/policy_sample.txt"
try:
    with open(file_path, "r") as file:
        document_text = file.read()
except FileNotFoundError:
    print("❌ Couldn't find the text file.")

# 3. Chunking: Split the text into smaller pieces
text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)

if 'document_text' in locals():
    chunks = text_splitter.split_text(document_text)

    # 4. Embedding: Turn the text chunks into numbers
    print("\n⏳ Loading embedding model...")
    embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    print("✅ Text successfully split and embedded!")

    # ---------------------------------------------------------
    # --- NEW CODE: PINECONE VECTOR DATABASE SETUP ------------
    # ---------------------------------------------------------
    
    print("\n--- Connecting to Pinecone ---")
    # Initialize Pinecone
    pc = Pinecone(api_key=pinecone_key)
    index_name = "financial-rag-index"

    # Check if our "filing cabinet" already exists. If not, create it!
    if index_name not in pc.list_indexes().names():
        print(f"⏳ Creating new database index '{index_name}' (this takes 30-60 seconds)...")
        pc.create_index(
            name=index_name,
            dimension=384, # THIS MUST MATCH OUR AI MODEL!
            metric="cosine", # How it measures similarity
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )
        # Pause the script until Pinecone finishes building the database
        while not pc.describe_index(index_name).status['ready']:
            time.sleep(1)

    print(f"✅ Connected to index: {index_name}")
    index = pc.Index(index_name)

    # Prepare our data to be uploaded
    print("\n⏳ Uploading data to the cloud database...")
    vectors_to_upload = []
    
    for i, chunk in enumerate(chunks):
        # Translate the text to numbers
        embedding = embeddings_model.embed_query(chunk)
        
        # Package it: (ID, numbers, english metadata)
        vector_id = f"chunk_{i}"
        metadata = {"text": chunk} 
        
        vectors_to_upload.append((vector_id, embedding, metadata))

    # Send it to Pinecone! (Upsert means Update or Insert)
    index.upsert(vectors=vectors_to_upload)
    
    print("✅ Success! Your document is now securely stored in Pinecone.")