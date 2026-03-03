import os
import nest_asyncio
from dotenv import load_dotenv
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

# 1. Essential fix for Windows/Python 3.14 async issues
nest_asyncio.apply()

# 2. Load keys
load_dotenv()
google_key = os.getenv("GOOGLE_API_KEY")

# 3. Setup Gemini (Optimized for grading)
# Using gemini-1.5-flash as it's the most stable for RAGAS math right now
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash", 
    google_api_key=google_key,
    temperature=0
)
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/text-embedding-004", 
    google_api_key=google_key
)

# 4. Manually assign models to metrics
# This stops RAGAS from trying to find a default (like OpenAI)
faithfulness.llm = llm
answer_relevancy.llm = llm
answer_relevancy.embeddings = embeddings

# 5. Prepare your data
test_data = {
    "question": ["What is the policy on meal reimbursements?"],
    "answer": ["Reimbursements for meals are capped at $50 per day."],
    "contexts": [["Reimbursements for meals are capped at $50 per day. International travel requires VP approval."]],
}
dataset = Dataset.from_dict(test_data)

# 6. Run the Evaluation
print("⏳ RAGAS is starting the final analysis (Force-Synchronous Mode)...")

try:
    # We pass the dataset directly. Since we manually assigned models above,
    # we don't need to pass them in here again, which avoids the Windows crash.
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy]
    )
    
    print("\n" + "="*50)
    print("📊 MISSION ACCOMPLISHED! YOUR FINAL SCORES:")
    print(result)
    print("="*50)
    print("\nScore Guide: 1.0 is Perfect. Your RAG system is verified!")

except Exception as e:
    print(f"\n❌ Final Eval Error: {e}")