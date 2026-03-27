from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DB_PATH = BASE_DIR / "db"
MODEL_PATH = BASE_DIR / "models/mistral.gguf"
LLAMA_PATH = BASE_DIR / "llama.cpp/build/bin/llama-cli"


def query(q):
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en"
    )

    db = Chroma(
        persist_directory=str(DB_PATH),
        embedding_function=embeddings
    )

    docs = db.similarity_search(q, k=3)

    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
Answer based only on the context below:

{context}

Question: {q}
"""

    result = subprocess.run(
        [str(LLAMA_PATH), "-m", str(MODEL_PATH), "-p", prompt, "-n", "300"],
        capture_output=True,
        text=True
    )

    print(result.stdout)


if __name__ == "__main__":
    while True:
        q = input("❓ Ask: ")
        query(q)
