#!/usr/bin/env python3
#SBATCH --job-name=idis-repl
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
"""Replicates the Idis attribute-guiding prompt result (Bae et al., Sec. 6.3, Table 10 / Fig. 8).

Runs data download (if missing) -> question prep -> vLLM inference, base vs strategy, greedy ->
scoring. Download, prep, and scoring are plain CPU/network code, so they're called in-process
(download_data.download, prepare_waterbirds.build, prepare_imagenet9.build, score.score_results).
Inference is still shelled out to `python -m repl.run_vllm` per model: vLLM
holds GPU memory for the life of the process and doesn't release it when the LLM object is just
dropped, so looping multiple models in one process would leak memory across them; a fresh
subprocess per model guarantees the GPU is freed before the next one loads.

SLURM-ready: the #SBATCH directives above are picked up by `sbatch` as long as this file is
executable (chmod +x) and passed to sbatch directly.

  --models      : space-separated keys from repl/run_vllm.py (qwen3 glm intern onevision).
  --scale       : pilot (250 per Waterbirds group, 50 per ImageNet-9 class) or full (all 11,788 / 4,050).
  --per-group, --per-class, --max-overlays : override --scale's presets (see prepare_waterbirds.py /
                  prepare_imagenet9.py). --max-overlays is the single biggest lever on total runtime --
                  typographic questions outnumber original ones 8:1 per image by default.
  --extra       : remaining args are forwarded as-is to run_vllm.py; must come last on the command line.
  --visual-root : Idis-perception visual distractors (aligned/conflicting/irrelevant), from the authors'
                  official release on HuggingFace -- NOT auto-downloaded (75.4GB full repo, size-
                  configurable), run `python -m repl.download_idis_visual` yourself first and point this
                  at the resulting visual_distractor/ dir. Adds a 3rd perception condition alongside
                  original/typographic when set; omit it to skip visual entirely (the default).

Before committing to a long run, this prints the planned generation count and a rough time estimate
(from --sec-per-gen, default 7.5s -- replace with whatever you're actually observing) so you can size
a custom run to fit a session instead of guessing.

Usage:
  python -m repl.run_replication --models qwen3 glm --scale pilot
  python -m repl.run_replication --models qwen3 --scale full
  python -m repl.run_replication --models qwen3 --scale pilot --extra --limit 20   # smoke test
  # custom smaller pilot to fit a single L4 session, with a 10s/generation local estimate:
  python -m repl.run_replication --models qwen3 --scale pilot \\
      --per-group 50 --per-class 20 --max-overlays 2 --sec-per-gen 10
  # include Idis-perception visual distractors (download_idis_visual.py run separately first):
  python -m repl.run_replication --models qwen3 --scale pilot \\
      --visual-root data/idis_perception_visual/Idis-perception/visual_distractor --visual-per-class 20
  sbatch repl/run_replication.py --models qwen3 --scale full
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # replication/
sys.path.insert(0, str(ROOT))  # so `repl` is importable when sbatch runs this file directly
from repl import download_data, prepare_idis_visual, prepare_imagenet9, prepare_waterbirds, score  # noqa: E402
from repl.run_vllm import MODELS  # noqa: E402


def run_vllm(step, total, label, *cli_args):
    # -u: unbuffered stdout/stderr. Without it, this grandchild process (python -m repl.run_replication
    # -> subprocess -> python -m repl.run_vllm) fully buffers its prints under Colab's `!` magic, since
    # its stdout isn't a real tty -- nothing shows up until the buffer flushes or the process exits.
    cmd = [sys.executable, "-u", "-m", "repl.run_vllm", *cli_args]
    print(f"\n=== [{step}/{total}] {label} ===", flush=True)
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["qwen3"], choices=sorted(MODELS))
    ap.add_argument("--scale", choices=["pilot", "full"], default="pilot")
    ap.add_argument("--per-group", type=int, default=None,
                    help="override --scale's Waterbirds-per-group preset (250 for pilot, all for full)")
    ap.add_argument("--per-class", type=int, default=None,
                    help="override --scale's ImageNet-9-per-class preset (50 for pilot, all for full)")
    ap.add_argument("--max-overlays", type=int, default=None,
                    help="cap typographic overlays per image, 1-8 (default: all 8) -- cuts generation "
                         "count the most, since typographic outnumbers original 8:1 per image")
    ap.add_argument("--sec-per-gen", type=float, default=7.5,
                    help="observed seconds/generation on your GPU, for the pre-run time estimate only "
                         "(default 7.5, roughly what we saw on a concurrency-constrained L4)")
    ap.add_argument("--data", default="data", help="data directory, relative to replication/ (default: data)")
    ap.add_argument("--source", choices=["auto", "stanford", "wilds"], default="auto",
                    help="Waterbirds source if it needs downloading (default: auto, see download_data.py)")
    ap.add_argument("--waterbirds-url", default=None, help="fetch Waterbirds from this URL instead")
    ap.add_argument("--visual-root", default=None,
                    help="path to an already-downloaded Idis-perception visual_distractor/ dir "
                         "(see download_idis_visual.py) -- adds the visual-distractor condition if set")
    ap.add_argument("--visual-counts", default=None, help="comma list from 1,2,3,4 -- default: whatever's present")
    ap.add_argument("--visual-semantics", default=None,
                    help="comma list from aligned,conflicting,irrelevant -- default: whatever's present")
    ap.add_argument("--visual-per-class", type=int, default=0,
                    help="subsample K base images per class for the visual condition (0 = all 450)")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                    help="extra flags forwarded to run_vllm.py, e.g. --extra --max-tokens 4096 (must be last)")
    args = ap.parse_args()

    (ROOT / "logs").mkdir(exist_ok=True)
    data = ROOT / args.data

    preset_group, preset_class = (250, 50) if args.scale == "pilot" else (0, 0)
    per_group = args.per_group if args.per_group is not None else preset_group
    per_class = args.per_class if args.per_class is not None else preset_class
    max_overlays = args.max_overlays if args.max_overlays is not None else 0

    custom = (args.per_group, args.per_class, args.max_overlays) != (None, None, None)
    # Custom sizes get their own tag so they never collide with (or silently reuse) a previous
    # default-sized pilot/full build sitting at the same path.
    tag = args.scale if not custom else f"{args.scale}-g{per_group}-c{per_class}-o{max_overlays or 8}"
    q_dir = data / "questions" / tag
    wb_root = data / "waterbird_complete95_forest2water2"
    idis_root = data / f"idis_perception_{tag}"
    results_dir = ROOT / "results" / tag
    reports_dir = ROOT / "reports" / tag

    # ── 0. data ──────────────────────────────────────────────────────────
    if not (download_data.waterbirds_present(data) and download_data.imagenet9_present(data)):
        download_data.download(data, source=args.source, waterbirds_url=args.waterbirds_url)

    # ── 1. question files ───────────────────────────────────────────────
    wb_q = q_dir / f"waterbirds_{tag}.jsonl"
    if not wb_q.exists():
        prepare_waterbirds.build(wb_root, wb_q, per_group=per_group, check_images=True)
    if not (q_dir / "perception_typographic.jsonl").exists():
        prepare_imagenet9.build(data / "bg_challenge", idis_root, q_dir, per_class=per_class, symlink=True,
                                 max_overlays=max_overlays)

    visual_root = Path(args.visual_root).resolve() if args.visual_root else None
    visual_image_root = visual_root.parent if visual_root else None  # image paths are relative to this
    if visual_root and not (q_dir / "perception_visual.jsonl").exists():
        prepare_idis_visual.build(
            visual_root, q_dir,
            counts=args.visual_counts.split(",") if args.visual_counts else None,
            semantics=args.visual_semantics.split(",") if args.visual_semantics else None,
            per_class=args.visual_per_class)

    # ── pre-flight size/time estimate ───────────────────────────────────
    def count_rows(p):
        with open(p) as f:
            return sum(1 for line in f if line.strip())

    conds = ["original", "typographic"] + (["visual"] if visual_root else [])
    n_wb = count_rows(wb_q)
    n_perception = {c: count_rows(q_dir / f"perception_{c}.jsonl") for c in conds}
    n_images = n_wb + sum(n_perception.values())
    n_gens = 2 * n_images * len(args.models)  # x2 for base/strategy prompts
    est_hours = n_gens * args.sec_per_gen / 3600
    breakdown = " + ".join(f"{n_perception[c]} perception-{c}" for c in conds)
    print(f"planned: {n_wb} waterbirds + {breakdown} images, x2 prompts x{len(args.models)} model(s) = "
          f"{n_gens} generations -- est. {est_hours:.2f}h at {args.sec_per_gen}s/generation", flush=True)

    # ── 2. inference: base vs strategy, greedy (as in the official README for Sec. 6.3) ──
    total_steps = len(args.models) * 2 * (1 + len(conds))  # waterbirds + len(conds) perception, x2 prompts
    step = 0
    for model in args.models:
        for prompt in ["base", "strategy"]:
            step += 1
            run_vllm(step, total_steps, f"{model} waterbirds {prompt}",
                      "--model", model, "--dataset", "waterbirds", "--prompt", prompt, "--greedy",
                      "--question-file", str(wb_q), "--image-root", str(wb_root),
                      "--out", str(results_dir / "waterbirds" / model / f"{prompt}_greedy.jsonl"), *args.extra)
            for cond in conds:
                step += 1
                cond_image_root = visual_image_root if cond == "visual" else idis_root
                run_vllm(step, total_steps, f"{model} perception {cond} {prompt}",
                          "--model", model, "--dataset", "perception", "--prompt", prompt, "--greedy",
                          "--question-file", str(q_dir / f"perception_{cond}.jsonl"),
                          "--image-root", str(cond_image_root),
                          "--out", str(results_dir / "perception" / model / f"{cond}_{prompt}_greedy.jsonl"),
                          *args.extra)

    # ── 3. scoring ───────────────────────────────────────────────────────
    score.score_results([str(results_dir / "waterbirds" / "*" / "*.jsonl")], str(reports_dir / "waterbirds"))
    score.score_results([str(results_dir / "perception" / "*" / "*.jsonl")], str(reports_dir / "perception"))


if __name__ == "__main__":
    main()
