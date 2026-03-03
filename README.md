# Financial Policy RAG Pipeline with Automated Evaluation

An end-to-end Retrieval-Augmented Generation (RAG) system built to provide high-precision answers to financial policy queries. This project features a full ingestion, retrieval, and automated evaluation stack.

## 🚀 Features
* **LLM Engine**: Powered by **Google Gemini 2.5 Flash** for context-aware generation.
* **Vector Database**: Implemented **Pinecone Serverless** for high-speed document retrieval.
* **Embeddings**: Utilized **HuggingFace all-MiniLM-L6-v2** for efficient text-to-vector translation.
* **Automated Evaluation**: Integrated the **RAGAS framework** to mathematically verify accuracy.

## 📊 Evaluation Results
The system achieved a **Faithfulness Score of 1.0**, proving that the assistant generates answers derived strictly from the provided context without hallucinations.

## 🛠️ Technical Challenges Overcome
* **Windows Async Compatibility**: Resolved complex `RuntimeError` and `nan` score issues caused by asynchronous task handling in Python 3.14 on Windows.
* **API Integration**: Navigated model deprecations and version shifts (Gemini 1.5 vs 2.5) to ensure stable performance.