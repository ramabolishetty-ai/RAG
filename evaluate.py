import time
import wandb
from datasets import load_dataset
from torch.utils.tensorboard import SummaryWriter
from rag_pipeline import rag_app, llm, retriever

wandb.init(project="reflective-rag", job_type="benchmark-eval")
tb_writer = SummaryWriter(log_dir="runs/eval_benchmark")

dataset = load_dataset("squad_v2", split="validation[:50]")

def run_baseline_rag(question: str) -> str:
    docs = retriever.invoke(question)
    context = "\n\n".join(d.page_content for d in docs)
    prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    return llm.invoke(prompt).strip()

def judge_faithfulness(context: str, answer: str) -> int:
    prompt = (
        f"Context:\n{context}\n\nAnswer:\n{answer}\n\n"
        "Is the answer 100% supported by the context with zero hallucinations? Reply 1 for Yes, 0 for No:"
    )
    score = llm.invoke(prompt).strip()
    return 1 if score.startswith("1") else 0

table = wandb.Table(columns=["question", "baseline_answer", "reflective_answer", "retries", "baseline_grounded", "reflective_grounded"])
baseline_scores, reflective_scores, total_retries = [], [], []

for idx, row in enumerate(dataset):
    q = row["question"]

    # 1. Baseline Single-Pass RAG
    base_ans = run_baseline_rag(q)
    base_ctx = "\n\n".join(d.page_content for d in retriever.invoke(q))
    base_ok = judge_faithfulness(base_ctx, base_ans)

    # 2. Reflective RAG Loop
    t0 = time.time()
    res = rag_app.invoke({"question": q, "query": q, "docs": [], "draft": "", "critique": "", "retries": 0})
    latency = time.time() - t0

    ref_ans = res["draft"]
    ref_ctx = "\n\n".join(res["docs"])
    ref_ok = judge_faithfulness(ref_ctx, ref_ans)

    baseline_scores.append(base_ok)
    reflective_scores.append(ref_ok)
    total_retries.append(res["retries"])

    table.add_data(q, base_ans, ref_ans, res["retries"], base_ok, ref_ok)
    wandb.log({"eval_latency_sec": latency, "eval_retries": res["retries"]})

    tb_writer.add_scalar("Eval/Latency_Sec", latency, idx)
    tb_writer.add_scalar("Eval/Retries", res["retries"], idx)
    tb_writer.add_scalars("Eval/Running_Grounding_Rate", {
        "Baseline": sum(baseline_scores) / len(baseline_scores),
        "Reflective": sum(reflective_scores) / len(reflective_scores),
    }, idx)

base_rate = sum(baseline_scores) / len(baseline_scores)
ref_rate = sum(reflective_scores) / len(reflective_scores)
avg_retries = sum(total_retries) / len(total_retries)

tb_writer.add_hparams(
    {"model": "Qwen2.5-7B-Instruct", "max_retries": 4, "top_k": 4},
    {
        "hparam/baseline_grounding_rate": base_rate,
        "hparam/reflective_grounding_rate": ref_rate,
        "hparam/avg_retries": avg_retries,
    },
)
tb_writer.close()

wandb.log({
    "baseline_grounding_rate": base_rate,
    "reflective_grounding_rate": ref_rate,
    "avg_retries": avg_retries,
    "eval_results_table": table,
})
wandb.finish()
