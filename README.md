# Advanced RAG Pipeline 🚀

This repository contains a high-performance Retrieval-Augmented Generation (RAG) pipeline built with **LangChain**, **Gemini 2.5 Flash**, and **ChromaDB**.

## 🧠 Advanced Features
- **Multi-Query Expansion:** Generates semantic variations of user prompts to improve retrieval hits.
- **Cross-Encoder Reranking:** Re-scores retrieved documents using `ms-marco-MiniLM` to ensure the highest contextual relevance.
- **MMR Search:** Uses Maximum Marginal Relevance to balance result relevance and diversity.
- **Robust Chunking:** Implements Recursive Character Splitting for better context retention.

## 🛠️ Tech Stack
- **LLM:** Google Gemini 2.5 Flash
- **Vector Store:** ChromaDB
- **Embeddings:** HuggingFace `all-MiniLM-L6-v2`
- **Reranker:** CrossEncoder `ms-marco-MiniLM-L-6-v2`
- **Framework:** LangChain

## 🚀 Getting Started
1. Clone the repo.
2. Install dependencies: `pip install -r requirements.txt`.
3. Create a `.env` file and add your `GEMINI_API_KEY`.
4. Run the app: `python app.py`.