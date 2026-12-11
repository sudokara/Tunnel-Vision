"""Launch from the repository root: modal run --detach reasoning_budget/run_modal.py ..."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from page_masking.modal_common import app, launch


@app.local_entrypoint()
def main(stage: str = "prepare", name: str = "", model: str = "Qwen/Qwen3-VL-8B-Thinking",
         adapter: str = "", questions: int = 16, conditions: str = "clean,random_2_middle,nearby_2_middle",
         responses: int = 1, seed: int = 1001, precision: str = "bf16", context_tokens: int = 32768,
         image_tokens: int = 1024, budgets: str = "512,2048,8192", answer_tokens: int = 1024,
         retry_failed: bool = False):
    launch("reasoning_budget", stage, name, model, adapter, questions, conditions, responses, seed,
           precision, context_tokens, image_tokens, 8192, budgets, answer_tokens, retry_failed)
