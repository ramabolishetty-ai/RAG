import time
import gradio as gr
import wandb
from fastapi import FastAPI
from pydantic import BaseModel
from torch.utils.tensorboard import SummaryWriter
from rag_pipeline import rag_app

app = FastAPI(title="Reflective RAG API")

tb_writer = SummaryWriter(log_dir="runs/inference")
request_step = 0

class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    answer: str
    critique: str
    retries: int
    sources: list[str]

@app.post("/ask", response_model=QueryResponse)
def ask_endpoint(req: QueryRequest):
    global request_step
    request_step += 1

    initial_state = {
        "question": req.question,
        "query": req.question,
        "docs": [],
        "draft": "",
        "critique": "",
        "retries": 0,
    }

    t0 = time.time()
    result = rag_app.invoke(initial_state)
    latency = time.time() - t0
    passed = int(result["critique"].upper().startswith("PASS"))

    wandb.log({
        "query_retries": result["retries"],
        "passed_grounding": passed,
        "latency_sec": latency,
    })

    tb_writer.add_scalar("Inference/Retries", result["retries"], request_step)
    tb_writer.add_scalar("Inference/Grounding_Pass", passed, request_step)
    tb_writer.add_scalar("Inference/Latency_Sec", latency, request_step)
    tb_writer.add_text("Inference/Sample_Trace", f"**Q:** {req.question}\n\n**A:** {result['draft']}", request_step)
    tb_writer.flush()

    return QueryResponse(
        answer=result["draft"],
        critique=result["critique"],
        retries=result["retries"],
        sources=result["docs"],
    )

def gradio_interface(question: str):
    res = ask_endpoint(QueryRequest(question=question))
    trace = f"Total Reflection Retries: {res.retries}\nFinal Critic Verdict: {res.critique}"
    sources_text = "\n\n---\n\n".join(res.sources)
    return res.answer, trace, sources_text

with gr.Blocks(title="Reflective RAG Inspector") as demo:
    gr.Markdown("## Reflective RAG System (LangGraph + Qdrant + Hugging Face)")
    question_box = gr.Textbox(label="Ask a Question", placeholder="Enter your query...")
    submit_btn = gr.Button("Run Reflective RAG", variant="primary")

    answer_out = gr.Textbox(label="Verified Answer", lines=5)
    with gr.Accordion("Reflection Trace & Retrieved Context", open=False):
        trace_out = gr.Textbox(label="Critique & Retry Logs", lines=3)
        sources_out = gr.Textbox(label="Approved Context Chunks", lines=6)

    submit_btn.click(
        fn=gradio_interface,
        inputs=[question_box],
        outputs=[answer_out, trace_out, sources_out],
    )

app = gr.mount_gradio_app(app, demo, path="/ui")
