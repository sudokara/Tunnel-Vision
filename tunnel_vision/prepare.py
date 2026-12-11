"""Download pinned QA metadata, select nested subsets, and fetch ONLY gold pages."""
import argparse
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from . import DATASET_ID, DATASET_REVISION, DOMAINS, MODALITIES
from .common import digest, exclusive_lock, write_json, write_jsonl


def image_identity(repo_path):
    path = PurePosixPath(repo_path)
    if path.is_absolute() or ".." in path.parts or len(path.parts) != 4 or path.parts[0] != "images":
        raise ValueError(f"Unexpected image path: {repo_path}")
    match = re.fullmatch(r"(.+)_page_(\d+)\.png", path.name)
    if not match or match[1] != path.parts[2]:
        raise ValueError(f"Cannot resolve document/page ID: {repo_path}")
    doc = "/".join(path.parts[1:3])
    page = int(match[2])
    return doc, page, f"{doc}/page_{page:04d}"


def normalize(row, revision):
    if not row["gt_image_paths"]:
        raise ValueError("Question has no annotated evidence pages")
    if len(row["gt_image_paths"]) != len(set(row["gt_image_paths"])):
        raise ValueError("Duplicate annotated evidence page")
    if not set(row["gt_image_paths"]).issubset(row["longdoc_image_paths"]):
        raise ValueError("Gold pages are missing from the document page list")
    paths = sorted(row["gt_image_paths"], key=lambda p: image_identity(p)[:2])
    return {
        "question_id": digest([row["domain"], row["question"]])[:20],
        "question": row["question"], "gold_answer": row["answer"],
        "domain": row["domain"], "answer_type": row["answer_type"],
        "question_type": row["question_type"], "dataset_revision": revision,
        "gold_image_paths": paths,
        "gold_page_ids": [image_identity(p)[2] for p in paths],
        "source_document_ids": sorted({image_identity(p)[0] for p in paths}),
        "longdoc_image_paths": row["longdoc_image_paths"],
    }


def balanced_order(rows, seed):
    """Every 32-row cycle visits every domain/modality cell once; prefixes are nested."""
    pools = defaultdict(list)
    for row in rows:
        if row["domain"] not in DOMAINS or row["answer_type"] not in MODALITIES:
            raise ValueError(f"Unexpected domain/modality: {row['domain']}/{row['answer_type']}")
        pools[(row["domain"], row["answer_type"])].append(row)
    for pool in pools.values():
        pool.sort(key=lambda row: digest([seed, row["question_id"]]))
    order = []
    for cycle in range(max(map(len, pools.values()))):
        for modality_round in range(len(MODALITIES)):
            for di, domain in enumerate(DOMAINS):
                mod = MODALITIES[(di + modality_round + cycle) % len(MODALITIES)]
                pool = pools[(domain, mod)]
                if cycle < len(pool):
                    order.append(pool[cycle])
    return order


def load_qa(data_root, revision, qa_dir=None):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    rows = []
    for domain in DOMAINS:
        name = f"{domain}-00000-of-00001.parquet"
        file = Path(qa_dir) / name if qa_dir else Path(hf_hub_download(
            DATASET_ID, f"data/{name}", repo_type="dataset", revision=revision,
            local_dir=str(data_root),
        ))
        domain_rows = pq.read_table(file).to_pylist()
        if any(row["domain"] != domain for row in domain_rows):
            raise ValueError(f"Wrong domain in {file}")
        rows.extend(normalize(row, revision) for row in domain_rows)
    if len({r["question_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate question identifiers")
    return rows


def download_images(paths, root, workers, revision=DATASET_REVISION):
    from huggingface_hub import hf_hub_download
    from PIL import Image

    def download(path):
        filename = hf_hub_download(DATASET_ID, path, repo_type="dataset", revision=revision,
                                   local_dir=str(root))
        with Image.open(filename) as image:
            image.verify()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            for i, _ in enumerate(pool.map(download, paths), 1):
                if i % 100 == 0 or i == len(paths):
                    print(f"Downloaded and verified {i}/{len(paths)} images", flush=True)
        except BaseException:
            # Cancel queued requests rather than flooding an already rate-limited server.
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    return len(paths)


def prepare(args):
    root = Path(args.data_root)
    root.mkdir(parents=True, exist_ok=True)
    sizes = sorted(set(args.sizes))
    if not sizes or min(sizes) < 1:
        raise ValueError("Subset sizes must be positive")
    master_size = max(args.master_size, max(sizes))
    selection_config = {"dataset_id": DATASET_ID, "revision": args.revision,
                        "seed": args.seed, "master_size": master_size}
    with exclusive_lock(root / ".prepare.lock"):
        selection_path = root / "selection.json"
        if selection_path.exists():
            previous = json.loads(selection_path.read_text())
            if previous["config"] != selection_config:
                raise ValueError("Selection configuration changed. Use a different --data-root.")
        rows = load_qa(root, args.revision, args.qa_dir)
        order = balanced_order(rows, args.seed)
        if master_size > len(order):
            raise ValueError(f"Requested {master_size} questions, but only {len(order)} are available")
        selected = order[:master_size]
        for size in sizes:
            write_jsonl(root / f"manifest_{size}.jsonl", order[:size])
        documents = sorted({doc for row in selected for doc in row["source_document_ids"]})
        write_json(root / "held_out_documents.json", {
            "instructions": "Exclude ALL questions from these documents from future training/development.",
            "documents": documents,
            "questions_excluded_from_future_training": [r["question_id"] for r in rows
                if set(r["source_document_ids"]) & set(documents)],
        })
        write_json(selection_path, {"config": selection_config,
            "all_qa_count": len(rows), "master_manifest_hash": digest(selected),
            "domain_counts": dict(Counter(r["domain"] for r in selected)),
            "modality_counts": dict(Counter(r["answer_type"] for r in selected)),
            "mean_gold_pages": sum(len(r["gold_image_paths"]) for r in selected) / len(selected),
            "max_gold_pages": max(len(r["gold_image_paths"]) for r in selected),
        })
        if not args.skip_images:
            image_size = args.image_subset_size or master_size
            if image_size < 1 or image_size > master_size:
                raise ValueError("--image-subset-size must be within the master selection")
            paths = sorted({p for row in selected[:image_size] for p in row["gold_image_paths"]})
            download_images(paths, root, args.download_workers, args.revision)
        print(json.dumps(json.loads(selection_path.read_text()), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/unidoc")
    parser.add_argument("--sizes", nargs="+", type=int, default=[50, 200])
    parser.add_argument("--master-size", type=int, default=200)
    parser.add_argument("--image-subset-size", type=int, help="Download only this nested prefix's images")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--revision", default=DATASET_REVISION)
    parser.add_argument("--download-workers", type=int, default=4)
    parser.add_argument("--qa-dir", help="Existing pinned Parquet directory (offline metadata preparation)")
    parser.add_argument("--skip-images", action="store_true", help="Prepare manifests only")
    args = parser.parse_args()
    if args.download_workers < 1:
        parser.error("--download-workers must be positive")
    prepare(args)


if __name__ == "__main__":
    main()
