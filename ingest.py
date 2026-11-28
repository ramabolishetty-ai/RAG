import os
from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = "docs"
DATA_DIR = "./data"

def ingest_documents():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        print(f"Created {DATA_DIR}/. Add your source files there and re-run.")
        return

    raw_docs = SimpleDirectoryReader(DATA_DIR, recursive=True).load_data()
    if not raw_docs:
        print(f"No documents found in {DATA_DIR}/. Add files and re-run.")
        return
    print(f"Loaded {len(raw_docs)} raw documents.")

    splitter = SentenceSplitter(chunk_size=512, chunk_overlap=64)
    nodes = splitter.get_nodes_from_documents(raw_docs)

    lc_docs = [
        Document(
            page_content=node.get_content(),
            metadata={"source": node.metadata.get("file_name", "unknown")},
        )
        for node in nodes
    ]
    print(f"Created {len(lc_docs)} text chunks.")

    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

    client = QdrantClient(url=QDRANT_URL)
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    )

    QdrantVectorStore.from_documents(
        documents=lc_docs,
        embedding=embeddings,
        url=QDRANT_URL,
        collection_name=COLLECTION_NAME,
    )
    print(f"Successfully indexed {len(lc_docs)} chunks into Qdrant collection '{COLLECTION_NAME}'.")

if __name__ == "__main__":
    ingest_documents()
