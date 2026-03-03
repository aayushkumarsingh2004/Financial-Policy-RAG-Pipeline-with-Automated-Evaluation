import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from pinecone import Pinecone
from langchain_google_genai import ChatGoogleGenerativeAI

# 1. Load the secret keys
load_dotenv()
pinecone_key = os.getenv("PINECONE_API_KEY")
google_key = os.getenv("GOOGLE_API_KEY")

print("--- Starting Full RAG Pipeline Test ---")

# 2. Reconnect to our AI model and Database
print("⏳ Loading embedding model...")
embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

print("⏳ Connecting to Pinecone...")
pc = Pinecone(api_key=pinecone_key)
index = pc.Index("financial-rag-index")

# 3. Ask a question!
user_question = "What is the policy on meal reimbursements?"
print(f"\n❓ User Question: '{user_question}'")

# 4. Translate the question into numbers & Search Pinecone
question_embedding = embeddings_model.embed_query(user_question)
search_results = index.query(
    vector=question_embedding,
    top_k=2,
    include_metadata=True
)

# 5. Extract the text from the search results (Our "Context")
retrieved_text = ""
for match in search_results['matches']:
    retrieved_text += match['metadata']['text'] + "\n"

print(f"\n✅ Retrieved this context from database:\n{retrieved_text}")

# ---------------------------------------------------------
# --- GENERATION WITH GOOGLE GEMINI -----------------------
# ---------------------------------------------------------

print("⏳ Asking Google Gemini to generate an answer...")

# Initialize the free Gemini AI with the ACTIVE model
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash", 
    google_api_key=google_key,
    temperature=0.1
)

# Create the prompt: Tell the AI strictly to use ONLY the provided text
prompt = f"""
You are a helpful financial assistant. Answer the user's question using ONLY the context provided below. 
If the answer is not in the context, say "I don't know based on the provided policies."

Context:
{retrieved_text}

Question: {user_question}

Answer:
"""

try:
    # Get the answer from Gemini!
    response = llm.invoke(prompt)

    print("\n" + "="*50)
    print("🤖 AI Final Answer:")
    print(response.content)
    print("="*50)

except Exception as e:
    print(f"\n❌ AI Generation Error: {e}")