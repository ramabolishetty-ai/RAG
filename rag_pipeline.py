import os
from typing import TypedDict, List
import torch
import wandb
from transformers import pipeline
from langchain_huggingface import HuggingFacePipeline, HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from langgraph.graph import StateGraph, END

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = "docs"

# 1. Initialize Experiment Tracking
wandb.init(project="reflective-rag", job_type="inference-eval", mode=os.getenv("WANDB_MODE", "online"))

# 2. Load Local Hugging Face Model (PyTorch) & Embeddings
hf_pipe = pipeline(
    "text-generation",
    model="Qwen/Qwen2.5-7B-Instruct",
    torch_dtype=torch.bfloat16,
    device_map="auto",
    max_new_tokens=512,
    return_full_text=False,
)
llm = HuggingFacePipeline(pipeline=hf_pipe)
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

# 3. Connect Qdrant Vector Store
client = QdrantClient(url=QDRANT_URL)
vectorstore = QdrantVectorStore(
    client=client, collection_name=COLLECTION_NAME, embedding=embeddings
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# 4. Define Graph State
class RagState(TypedDict):
    question: str
    query: str
    docs: List[str]
    draft: str
    critique: str
    retries: int

# 5. Graph Nodes
def retrieve_node(state: RagState):
    results = retriever.invoke(state["query"])
    return {"docs": [doc.page_content for doc in results]}

def grade_retrieval_node(state: RagState):
    context = "\n\n".join(state["docs"])
    prompt = (
        f"Question: {state['question']}\nContext:\n{context}\n\n"
        "Does the context contain facts to answer the question? "
        "Reply ONLY 'PASS' or write a better search query:"
    )
    verdict = llm.invoke(prompt).strip()
    if verdict.upper().startswith("PASS"):
        return {"critique": "PASS"}
    return {"query": verdict, "critique": "RETRY", "retries": state["retries"] + 1}

def generate_node(state: RagState):
    context = "\n\n".join(f"[{i+1}] {d}" for i, d in enumerate(state["docs"]))
    prompt = (
        f"Answer using ONLY the context below and cite chunk numbers.\n"
        f"Previous critique to fix: {state.get('critique', 'None')}\n\n"
        f"Context:\n{context}\n\nQuestion: {state['question']}\nAnswer:"
    )
    return {"draft": llm.invoke(prompt).strip()}

def verify_grounding_node(state: RagState):
    context = "\n\n".join(state["docs"])
    prompt = (
        f"Context:\n{context}\n\nDraft:\n{state['draft']}\n\n"
        "Are all claims strictly supported by the context? "
        "Reply ONLY 'PASS' or list unsupported claims:"
    )
    verdict = llm.invoke(prompt).strip()
    return {"critique": verdict, "retries": state["retries"] + 1}

# 6. Build Conditional Graph
workflow = StateGraph(RagState)
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("grade_retrieval", grade_retrieval_node)
workflow.add_node("generate", generate_node)
workflow.add_node("verify_grounding", verify_grounding_node)

workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "grade_retrieval")
workflow.add_conditional_edges(
    "grade_retrieval",
    lambda s: "generate" if s["critique"] == "PASS" or s["retries"] >= 2 else "retrieve",
)
workflow.add_edge("generate", "verify_grounding")
workflow.add_conditional_edges(
    "verify_grounding",
    lambda s: END if s["critique"].upper().startswith("PASS") or s["retries"] >= 4 else "generate",
)

rag_app = workflow.compile()
