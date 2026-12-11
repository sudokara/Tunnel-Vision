"""Offline checks of Modal orchestration; never allocate cloud resources."""
import importlib.util
import subprocess
import sys
import types
from pathlib import Path

import pytest

from dataset_creation.build import make_manifests, split_questions
from dataset_creation.test_build import fixture_rows
from tunnel_vision.common import read_jsonl, write_json, write_jsonl


@pytest.fixture
def launcher(tmp_path, monkeypatch):
    class Image:
        def __getattr__(self, name):
            return lambda *args, **kwargs: self

    class App:
        def __init__(self, *args, **kwargs):
            self.functions = {}

        def function(self, **options):
            def decorate(function):
                self.functions[function.__name__] = options
                function.remote = function
                return function
            return decorate

        def local_entrypoint(self):
            return lambda function: function

    commits = []
    volume = types.SimpleNamespace(reload=lambda: None, commit=lambda: commits.append(True))
    fake = types.SimpleNamespace(App=App, Image=types.SimpleNamespace(debian_slim=lambda **kw: Image()),
        Volume=types.SimpleNamespace(from_name=lambda *a, **kw: volume),
        Secret=types.SimpleNamespace(from_dict=lambda values: values), is_local=lambda: True)
    monkeypatch.setitem(sys.modules, "modal", fake)
    path = Path(__file__).resolve().parents[1] / "run_on_modal.py"
    spec = importlib.util.spec_from_file_location("tv_modal_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.STORE = tmp_path / "volume"
    module.DATA_ROOT = module.STORE / "data/unidoc_source"
    module.DATASET = module.STORE / "data/unidoc_v2"
    splits, _ = split_questions(fixture_rows(), {"train": 32, "val": 16, "test": 24}, set(), 42)
    for name, rows in make_manifests(splits, 42).items():
        write_jsonl(module.DATASET / name, rows)
    write_json(module.DATASET / "dataset.json", {"fingerprint": "fixture"})
    write_json(module.DATASET / "image_verification.json", {"status": "complete", "dataset_fingerprint": "fixture"})
    return module, commits


@pytest.mark.parametrize("stage", ["smoke", "train", "infer", "base"])
@pytest.mark.parametrize("variant", ["clean", "distractor"])
def test_modal_reuses_cli_and_persists_outputs(launcher, monkeypatch, stage, variant):
    module, commits = launcher
    calls = []
    monkeypatch.setattr(module, "run_cli", lambda name, args, log: calls.append((name, args, log)))
    result = module.experiment(stage, "run1", variant, "Qwen/Qwen3-VL-8B-Thinking", "bf16",
                               32768, 1024, "", "val", 2, 1, 8192)
    run = module.STORE / "runs/run1"
    assert result == str(run)
    assert all(log.is_relative_to(run / "logs") for _, _, log in calls)
    assert len(commits) == (2 if stage in ("smoke", "train") else 1)
    if stage in ("smoke", "train"):
        assert [c[0] for c in calls[:2]] == ["tunnel_vision.train"] * 2
        assert "--dry-run" in calls[0][1] and "--dry-run" not in calls[1][1]
        assert len(read_jsonl(run / "inputs/train.jsonl")) == (2 if stage == "smoke" else 128)
        assert ("--max-steps" in calls[1][1]) == (stage == "smoke")
    assert [c[0] for c in calls[-2:]] == ["tunnel_vision.infer", "tunnel_vision.summarize"]
    inference = calls[-2][1]
    manifest = inference[inference.index("--manifest") + 1]
    assert len(read_jsonl(manifest)) == (2 if stage == "smoke" else 6)
    if stage == "base":
        assert "--adapter" not in inference
        assert not any(name == "tunnel_vision.train" for name, _, _ in calls)
    else:
        assert inference[inference.index("--adapter") + 1] == run / "train"
    assert inference[inference.index("--max-new-tokens") + 1] == (256 if stage == "smoke" else 8192)
    assert not any("judge" in name for name, _, _ in calls)


def test_modal_base_and_adapters_use_identical_test_contexts(launcher, monkeypatch):
    module, _ = launcher
    calls = []
    monkeypatch.setattr(module, "run_cli", lambda name, args, log: calls.append((name, args, log)))
    panels = []
    for stage, name in [("base", "base8b_v1"), ("infer", "clean8b_v1"), ("infer", "distractor8b_v1")]:
        module.main(stage=stage, name=name, eval_split="test", questions=24, responses=1)
        args = calls[-2][1]
        manifest = args[args.index("--manifest") + 1]
        panels.append(read_jsonl(manifest))
        assert args[args.index("--output-dir") + 1].name == "test_q24_r1_t8192"
        assert args[args.index("--model-id") + 1] == "Qwen/Qwen3-VL-8B-Thinking"
        assert args[args.index("--max-context-tokens") + 1] == 32768
        assert args[args.index("--max-image-tokens") + 1] == 1024
        assert args[args.index("--precision") + 1] == "bf16"
    assert panels[0] == panels[1] == panels[2]
    assert len(panels[0]) == 24 * 9


def test_modal_commits_on_failure_and_keeps_saved_inputs(launcher, monkeypatch):
    module, commits = launcher
    def fail(name, args, log):
        if name == "tunnel_vision.train" and "--dry-run" not in args:
            raise RuntimeError("training failed")
    monkeypatch.setattr(module, "run_cli", fail)
    with pytest.raises(RuntimeError, match="training failed"):
        module.experiment("train", "run1", "clean", "model", "bf16", 32768, 1024, "", "val", 2, 1, 8192)
    assert commits == [True]
    path = module.STORE / "runs/run1/inputs/train.jsonl"
    saved = path.read_bytes()
    with pytest.raises(ValueError, match="new --name"):
        module.save_inputs(path, [{"changed": True}])
    assert path.read_bytes() == saved


def test_modal_prepare_uses_no_gpu_and_validates_before_dispatch(launcher, monkeypatch):
    module, commits = launcher
    assert "gpu" not in module.app.functions["prepare"]
    assert module.app.functions["experiment"]["timeout"] == 86400
    calls = []
    monkeypatch.setattr(module, "run_cli", lambda *args: calls.append(args))
    module.main(stage="prepare")
    assert calls[0][0] == "dataset_creation.build" and "--download-images" in calls[0][1]
    assert commits == [True]
    with pytest.raises(ValueError, match="already-trained"):
        module.main(stage="infer")
    with pytest.raises(ValueError, match="without slashes"):
        module.main(stage="train", name="../escape")
    with pytest.raises(ValueError, match="checkpoint-N"):
        module.main(stage="train", resume="../checkpoint-1")
    assert len(calls) == 1


def test_modal_log_preserves_failed_process_exit(launcher, tmp_path, monkeypatch):
    module, _ = launcher
    (tmp_path / "failed_child.py").write_text("print('child output', flush=True)\nraise SystemExit(7)\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    popen = subprocess.Popen
    def local_process(command, **kwargs):
        return popen(command, **{**kwargs, "cwd": str(tmp_path)})
    monkeypatch.setattr(subprocess, "Popen", local_process)
    log = tmp_path / "logs/train.log"
    with pytest.raises(subprocess.CalledProcessError) as error:
        module.run_cli("failed_child", [], log)
    assert error.value.returncode == 7
    assert "child output" in log.read_text()
