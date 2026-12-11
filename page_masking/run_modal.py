"""Launch from the repository root: modal run --detach page_masking/run_modal.py ..."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from page_masking.modal_common import app, launch


@app.local_entrypoint()
def main(stage: str = "prepare", name: str = "", model: str = "Qwen/Qwen3-VL-8B-Thinking",
         adapter: str = "", questions: int = 16, conditions: str = "random_2_middle,nearby_2_middle",
         responses: int = 1, seed: int = 1001, precision: str = "bf16", context_tokens: int = 32768,
         image_tokens: int = 1024, max_new_tokens: int = 8192, retry_failed: bool = False):
    launch("page_masking", stage, name, model, adapter, questions, conditions, responses, seed,
           precision, context_tokens, image_tokens, max_new_tokens, retry_failed=retry_failed)
