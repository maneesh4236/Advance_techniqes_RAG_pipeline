from dotenv import load_dotenv
import os
import time
from functools import lru_cache

# =========================
# IMPORTS
# =========================
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder

# ✅ NEW GEMINI SDK
from google import genai

# =========================
# CONFIG
# =========================
PDF_PATH = "C:/Users/SUTRAVE MANEESH/Downloads/system_tets.pdf"
CHROMA_DIR = "chroma_db"

client = genai.Client(api_key="AIzaSyB9MewLSDrwLqx9spN4FObVzZizzzEIbv0")

# =========================
# STEP 0: QUERY NORMALIZATION (FIX YOUR ISSUE)
# =========================
def normalize_query(query):
    query = query.lower().strip()
    if not query.endswith("?"):
        query += "?"
    return query


# =========================
# STEP 1: LOAD PDF
# =========================
def load_documents(pdf_path):
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    for doc in documents:
        doc.metadata["source"] = "resume"

    return documents


# =========================
# STEP 2: SPLIT TEXT
# =========================
def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50
    )
    return splitter.split_documents(documents)


# =========================
# STEP 3: EMBEDDINGS
# =========================
def create_embeddings():
    return HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )


# =========================
# STEP 4: DB
# =========================
def create_or_load_db(docs, embedding):
    if os.path.exists(CHROMA_DIR):
        print("🔄 Loading DB...")
        return Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=embedding
        )
    else:
        print("🆕 Creating DB...")
        return Chroma.from_documents(
            docs,
            embedding,
            persist_directory=CHROMA_DIR
        )


# =========================
# STEP 5: RERANKER
# =========================
reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

def rerank(query, docs):
    pairs = [(query, d.page_content) for d in docs]
    scores = reranker.predict(pairs)

    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in ranked[:5]]


# =========================
# STEP 6: GEMINI CALL (NEW SDK)
# =========================
@lru_cache(maxsize=100)
def ask_gemini(prompt):
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash-lite",
                contents=prompt
            )
            return response.text
        except Exception as e:
            print("Retrying...", e)
            time.sleep(5)
    return "❌ Error"


# =========================
# STEP 7: MULTI QUERY
# =========================
def generate_queries(query):
    return [
        query,
        f"Explain {query}",
        f"Details about {query}",
        f"In resume context: {query}"
    ]


# =========================
# STEP 8: BUILD CONTEXT
# =========================
def build_context(docs):
    context = ""
    for i, doc in enumerate(docs):
        context += f"[Chunk {i+1}]:\n{doc.page_content}\n\n"
    return context


# =========================
# STEP 9: MAIN RAG
# =========================
def ask_question(db, query):

    query = normalize_query(query)

    queries = generate_queries(query)
    all_docs = []

    for q in queries:
        docs = db.max_marginal_relevance_search(
            q,
            k=7,
            fetch_k=30
        )
        all_docs.extend(docs)

    # Remove duplicates
    unique_docs = list({doc.page_content: doc for doc in all_docs}.values())

    # Fallback if empty
    if len(unique_docs) == 0:
        print("⚠️ Fallback triggered")
        unique_docs = db.similarity_search(query, k=5)

    # Rerank
    top_docs = rerank(query, unique_docs)

    context = build_context(top_docs)

    prompt = f"""
You are a document QA system.

Rules:
1. Use ONLY the provided context
2. You MAY perform reasoning or calculations based on the context
3. Do NOT hallucinate facts not present
4. If truly not derivable → say "Not found in document"

Example:
- If dates are given → calculate duration
- If multiple experiences → sum durations

Context:
{context}

Question:
{query}

Answer:
"""

    return ask_gemini(prompt)


# =========================
# MAIN
# =========================
def main():
    print("🚀 Advanced RAG System Starting...\n")

    docs = load_documents(PDF_PATH)
    docs = split_documents(docs)
    embedding = create_embeddings()
    db = create_or_load_db(docs, embedding)

    print("\n✅ Ready!\n")

    while True:
        query = input("💬 Ask (exit to quit): ")

        if query.lower() == "exit":
            break

        answer = ask_question(db, query)

        print("\n🤖 Answer:\n", answer)
        print("\n" + "="*60 + "\n")


if __name__ == "__main__":
    main()