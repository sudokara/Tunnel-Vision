"""Offline checks of split isolation, controlled variants, and human-review boundaries."""
import argparse
import json
from collections import Counter, defaultdict

import pytest

from dataset_creation.build import (build, context,
                                    document_key, make_manifests, page_pool, split_questions)
from dataset_creation.export_dpo import export
from tunnel_vision import DOMAINS, MODALITIES
from tunnel_vision.common import digest, read_jsonl, write_json, write_jsonl
from tunnel_vision.prepare import download_images, image_identity


def fixture_rows():
    rows = []
    for d in range(80):
        domain = DOMAINS[d % len(DOMAINS)]
        pages = [f"images/{domain}/{d}/{d}_page_{p:04d}.png" for p in range(1, 9)]
        for j in range(2):
            rows.append({"question_id": f"q{d}-{j}", "question": f"Question {d}-{j}?", "gold_answer": "20 kg",
                         "domain": domain, "answer_type": MODALITIES[(d + j) % len(MODALITIES)],
                         "question_type": "factual_retrieval", "dataset_revision": "test",
                         "gold_image_paths": pages[1:3], "gold_page_ids": [image_identity(p)[2] for p in pages[1:3]],
                         "source_document_ids": [f"{domain}/{d}"], "longdoc_image_paths": pages})
    return rows


@pytest.fixture
def dataset():
    rows = fixture_rows()
    reserved = set(rows[0]["source_document_ids"])
    splits, excluded = split_questions(rows, {"train": 32, "val": 16, "test": 24}, reserved, 42)
    return splits, make_manifests(splits, 42), reserved, excluded


def test_document_split_is_reproducible_and_reserves_prior_documents(dataset):
    splits, _, reserved, excluded = dataset
    again, _ = split_questions(list(reversed(fixture_rows())), {"train": 32, "val": 16, "test": 24}, reserved, 42)
    assert splits == again
    assert [len(splits[s]) for s in ("train", "val", "test")] == [32, 16, 24]
    docs = [{d for q in splits[s] for d in q["source_document_ids"]} for s in ("train", "val", "test")]
    assert all(not d & reserved for d in docs)
    assert not docs[0] & docs[1] and not docs[0] & docs[2] and not docs[1] & docs[2]
    assert len(excluded) == 2
    with pytest.raises(ValueError, match="eligible train questions"):
        split_questions(fixture_rows(), {"train": 160, "val": 16, "test": 24}, reserved, 42)


def test_duplicate_pdf_under_another_domain_is_the_same_document():
    rows = fixture_rows()
    original = rows[0]
    old_doc = original["source_document_ids"][0]
    new_doc = "crm/0"
    alias = {**original, "question_id": "alias", "question": "Another question about PDF zero?", "domain": "crm",
             "source_document_ids": [new_doc],
             "gold_image_paths": [p.replace(old_doc, new_doc) for p in original["gold_image_paths"]],
             "gold_page_ids": [p.replace(old_doc, new_doc) for p in original["gold_page_ids"]],
             "longdoc_image_paths": [p.replace(old_doc, new_doc) for p in original["longdoc_image_paths"]]}
    assert len(page_pool([original, alias])) == len(original["longdoc_image_paths"])
    with pytest.raises(ValueError, match="non-gold"):
        context(original, [alias["gold_image_paths"][0]], "random", "beginning")
    _, excluded = split_questions(rows + [alias], {"train": 32, "val": 16, "test": 24}, {old_doc}, 42)
    assert "alias" in {q["question_id"] for q in excluded}
    splits, _ = split_questions(rows + [alias], {"train": 32, "val": 16, "test": 24}, set(), 42)
    owners = defaultdict(set)
    for split, questions in splits.items():
        for q in questions:
            owners[document_key(q["source_document_ids"][0])].add(split)
    assert all(len(splits) == 1 for splits in owners.values())


def test_matched_sft_exposure_and_context_invariants(dataset):
    splits, files, _, _ = dataset
    clean, noisy = files["train_clean_sft.jsonl"], files["train_distractor_sft.jsonl"]
    assert set(files) == {"questions.jsonl", "train_clean_sft.jsonl", "train_distractor_sft.jsonl",
                          "train_dpo_contexts.jsonl", "val_dpo_contexts.jsonl", "val.jsonl",
                          "val_select.jsonl", "test.jsonl"}
    assert len(clean) == len(noisy) == 32 * 4
    assert Counter(r["question_id"] for r in clean) == Counter(r["question_id"] for r in noisy)
    assert all(not r["num_distractors"] for r in clean)
    assert Counter(r["num_distractors"] for r in noisy) == {0: 32, 1: 32, 2: 32, 4: 32}
    assert all(len({r["example_id"] for r in rows}) == len(rows)
               for name, rows in files.items() if name != "questions.jsonl")
    for rows in files.values():
        for r in rows:
            if "context_image_paths" not in r:
                continue
            assert len(set(r["context_image_paths"])) == len(r["context_image_paths"])
            indices = r["gold_page_indices"]
            assert [r["context_image_paths"][i] for i in indices] == r["gold_image_paths"]
            assert indices == list(range(indices[0], indices[0] + len(indices)))
            assert len(r["context_page_ids"]) == len(r["page_roles"]) == len(r["context_image_paths"])
            assert r["distractor_type"] in {"clean", "random", "nearby"}
            assert all(role == ("gold" if i in indices else r["distractor_type"])
                       for i, role in enumerate(r["page_roles"]))
            docs = {d for q in splits[r["split"]] for d in q["source_document_ids"]}
            assert set(r["context_document_ids"]) <= docs
            assert r["question"] in {q["question"] for q in splits[r["split"]]}
    for q in splits["train"]:
        variants = [r for r in noisy if r["question_id"] == q["question_id"]]
        assert len({r["target"] for r in variants}) == 1
        assert {r["distractor_type"] for r in variants} >= {"random", "nearby"}


def test_evaluation_order_changes_only_order_and_count_uses_nested_pages(dataset):
    splits, files, _, _ = dataset
    assert len(files["val.jsonl"]) == 16 * 9
    assert len(files["test.jsonl"]) == 24 * 9
    assert len(files["val_select.jsonl"]) == 16 * 3
    q = splits["test"][0]
    variants = {r["variant_id"]: r for r in files["test.jsonl"] if r["question_id"] == q["question_id"]}
    for kind in ("random", "nearby"):
        original = variants[f"{kind}_2_beginning"]
        for position in ("middle", "end"):
            other = variants[f"{kind}_2_{position}"]
            assert set(original["context_image_paths"]) == set(other["context_image_paths"])
            assert original["gold_image_paths"] == other["gold_image_paths"]
    assert set(variants["random_1_beginning"]["context_image_paths"]) <= set(variants["random_2_beginning"]["context_image_paths"])
    assert set(variants["random_2_beginning"]["context_image_paths"]) <= set(variants["random_4_beginning"]["context_image_paths"])
    nearby = variants["nearby_2_beginning"]
    non_gold = [p for p in nearby["context_image_paths"] if p not in q["gold_image_paths"]]
    assert [image_identity(p)[1] for p in non_gold] == [1, 4]
    with pytest.raises(ValueError, match="middle"):
        context(q, non_gold[:1], "nearby", "middle")


def test_dataset_freeze_blocks_overwriting_a_different_split(tmp_path, monkeypatch):
    import dataset_creation.build as module
    monkeypatch.setattr(module, "load_qa", lambda *args: fixture_rows())
    monkeypatch.setattr(module, "reserve_old_documents", lambda *args: set())
    args = argparse.Namespace(train=32, val=16, test=24, seed=42, data_root=tmp_path / "images",
                              output_dir=tmp_path / "dataset", qa_dir=None, exclude_documents=None,
                              download_images=False, workers=1)
    first = build(args)
    assert build(args) == first
    args.seed = 43
    with pytest.raises(ValueError, match="NEW"):
        build(args)
    assert json.loads((args.output_dir / "dataset.json").read_text()) == first
    args.seed = 42
    manifest_path = args.output_dir / "train_distractor_sft.jsonl"
    rows = read_jsonl(manifest_path)
    rows[0]["target"] = "Edited target"
    write_jsonl(manifest_path, rows)
    with pytest.raises(ValueError, match="refusing to overwrite"):
        build(args)
    assert read_jsonl(manifest_path)[0]["target"] == "Edited target"


def test_image_download_checks_image_bytes(tmp_path, monkeypatch):
    from PIL import Image
    import huggingface_hub
    from tunnel_vision import DATASET_REVISION
    valid = tmp_path / "valid.png"
    Image.new("RGB", (8, 8), "white").save(valid)
    requests = []

    def fetch(*args, **kwargs):
        requests.append(kwargs)
        return str(valid)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch)
    assert download_images(["images/energy/1/1_page_0001.png"], tmp_path, 1) == 1
    assert requests[-1]["revision"] == DATASET_REVISION
    assert download_images(["images/energy/1/1_page_0001.png"], tmp_path, 1, revision="other-revision") == 1
    assert requests[-1] == {"repo_type": "dataset", "revision": "other-revision", "local_dir": str(tmp_path)}
    valid.write_bytes(b"not an image")
    with pytest.raises(OSError):
        download_images(["images/energy/1/1_page_0001.png"], tmp_path, 1)


def test_dpo_export_rejects_stale_contexts_and_test_examples(dataset, tmp_path):
    _, files, _, _ = dataset
    folder = tmp_path / "dataset"
    folder.mkdir()
    for split in ("train", "val"):
        write_jsonl(folder / f"{split}_dpo_contexts.jsonl", files[f"{split}_dpo_contexts.jsonl"])
    write_json(folder / "dataset.json", {"fingerprint": "test", "config": {"file_hashes":
               {f"{s}_dpo_contexts.jsonl": digest(files[f'{s}_dpo_contexts.jsonl']) for s in ("train", "val")}}})
    row = files["train_dpo_contexts.jsonl"][0]
    review = {"example_id": row["example_id"], "context_hash": digest(row), "chosen": row["target"],
              "rejected": '<answer>wrong answer</answer><evidence>[]</evidence>', "approved": True,
              "reason": "Fixture only: known wrong answer."}
    path = tmp_path / "reviews.jsonl"
    write_jsonl(path, [review])
    export(folder, path, tmp_path / "dpo")
    pairs = read_jsonl(tmp_path / "dpo/train.jsonl")
    assert len(pairs) == 1 and pairs[0]["context_image_paths"] == row["context_image_paths"]
    write_jsonl(path, [{**review, "context_hash": "stale"}])
    with pytest.raises(ValueError, match="context_hash"):
        export(folder, path, tmp_path / "dpo")
    write_jsonl(path, [{**review, "example_id": files["test.jsonl"][0]["example_id"]}])
    with pytest.raises(ValueError, match="never test"):
        export(folder, path, tmp_path / "dpo")
