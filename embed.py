import os
import time
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from split import split_pdfs


def build_vector_store(persist_dir: str = "chroma_db") -> Chroma:
    """Load or build the Chroma vector store using Gemini embeddings."""
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("Add GOOGLE_API_KEY to .env")

    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001", api_key=api_key)
    vectorstore = Chroma(embedding_function=embeddings, persist_directory=persist_dir)

    if vectorstore._collection.count() > 0:
        print(f"Already indexed ({vectorstore._collection.count()} chunks) in {persist_dir}.")
        return vectorstore

    chunks = split_pdfs()
    print(f"Embedding {len(chunks)} chunks...")
    for i in range(0, len(chunks), 20):
        batch = chunks[i : i + 20]
        for attempt in range(5):
            try:
                vectorstore.add_documents(batch)
                print(f"Saved {min(i + 20, len(chunks))}/{len(chunks)}")
                break
            except Exception as exc:
                if ("429" not in str(exc) and "RESOURCE_EXHAUSTED" not in str(exc)) or attempt == 4:
                    raise
                print("Rate limit hit, waiting 62s...")
                time.sleep(62)

    return vectorstore


if __name__ == "__main__":
    build_vector_store()
