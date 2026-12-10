"""Check the local workflow without changing any actual experiment labels."""
import json
import os
from pathlib import Path
import subprocess
import sys


def test_apply_all_reviews_before_reusing_decisions_and_plotting(tmp_path):
    reviews = tmp_path / "reviews"
    reviews.mkdir()
    models = ["base8b_v1", "clean8b_v1", "distractor8b_v1"]
    for model in models:
        (reviews / f"human_review_{model}_test_q32_r1_t8192.jsonl").write_text("")
    binary = tmp_path / "bin"
    binary.mkdir()
    fake = binary / "python3"
    fake.write_text(f"#!{sys.executable}\nimport json,os,sys\n"
                    "with open(os.environ['TV_TEST_CALLS'], 'a') as f: f.write(json.dumps(sys.argv[1:]) + '\\n')\n")
    fake.chmod(0o755)
    log = tmp_path / "calls.jsonl"
    script = Path(__file__).resolve().parents[1] / "scripts/finalize_test_reviews.sh"
    subprocess.run(["bash", str(script), str(reviews)], check=True,
                   env={**os.environ, "PATH": f"{binary}:{os.environ['PATH']}", "TV_TEST_CALLS": str(log)})
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(calls) == 15
    assert all(call[:2] == ["-m", "tunnel_vision.adjudicate"] for call in calls[:3])
    assert not any("tunnel_vision.judge" in call for call in calls)
    for i, model in enumerate(models):
        review, summary, plot = calls[3 + i*3:6 + i*3]
        assert review[:2] == ["-m", "tunnel_vision.review"]
        assert "--history-root" in review
        assert summary[:2] == ["-m", "tunnel_vision.summarize"]
        assert plot[0] == "midreport/clean8b_v1/generate.py"
        assert plot[plot.index("--out-dir") + 1] == f"midreport/test32/{model}"
    assert calls[-3] == ["midreport/test32/compare.py"]
    assert calls[-2] == ["midreport/test32/sft_analysis.py"]
    assert calls[-1] == ["midreport/test32/page_order.py"]
