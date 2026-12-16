"""Prototype only -- touches no pipeline code or saved data under lab/data/.

Extends the block-tagging prototypes (_prototype_fixed_chunk_tagging.py,
_prototype_chunk_tagging_larger_model.py) past "does a single block's tags look sensible" to
"does the REST of the pipeline (build_concepts' embed+cluster+dedup) still produce a coherent
concept library when fed block-level tags instead of whole-document tags?" Atlas's refinement
stage has so far only ever seen whole-doc tags, so block-tag quality alone doesn't tell us
whether clustering/dedup still behaves once the tag pool's granularity changes.

Runs the REAL, unmodified build_concepts() on two tag pools built from the SAME N documents (so
clustering code and sample size are controlled for; only tagging granularity differs):
  (a) the existing whole-document tags, already in lab/data/tags.jsonl
  (b) fresh tags for each document's 32-token blocks, generated here via qwen3:8b (the winning
      candidate from the prior prototype's small-model/large-model/judge comparison)

Everything -- intermediate tag files and clustered concept libraries -- is written under
lab/_prototype_data/, never touching lab/data/. Each stage is skipped if its output file already
exists, same coarse-grained idempotency convention as the real pipeline.
"""
import json
import os
import re

import requests
from tokenizers import Tokenizer

from babysteerling.data.babyatlas import build_concepts
from babysteerling.data.babyatlas.build_concepts import normalize_tag

N_SAMPLE_DOCS = 200  # tags.jsonl rows are already a random subsample order (tag_chunks.py
# shuffles its reservoir before writing), so "first N" = a random N-doc sample of the 4939 total
BLOCK_LEN = 32  # matches configs/model/backbone/dlm.yaml's diff_block_len
TAGS_PER_CLUSTER_TARGET = 78  # calibrated from the real run: 11645 unique tags / k=150

OLLAMA_HOST = "http://localhost:11434"
TAG_MODEL = "qwen3:8b"

DATA_DIR = "data"
OUT_DIR = "_prototype_data"
REPORT_PATH = "reports/pipeline_quality_smoke.txt"

BLOCK_PROMPT_TEMPLATE = (
    "Read the following short children's story for context. Then look ONLY at the highlighted "
    "excerpt below (a small part of the story) and list 1 to 5 free-form tags describing "
    "whatever characters, setting, theme, plot event, or tone are evidenced SPECIFICALLY within "
    "that excerpt -- not the rest of the story. If the excerpt is too generic/transitional to "
    "support any specific tag, respond with an empty JSON array. Respond with ONLY a JSON array "
    "of short lowercase tag strings, no other text.\n\n"
    "Full story:\n{document}\n\n"
    "Excerpt to tag:\n{excerpt}\n\nTags for the excerpt only:"
)


def call_ollama(prompt_text, model=TAG_MODEL, timeout=180):
    resp = requests.post(
        f"{OLLAMA_HOST}/api/chat",
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt_text}],
            "stream": False,
            "think": False,  # native /api/chat honors this; OpenAI-compat endpoint doesn't
            "options": {"temperature": 0.0},
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def parse_tags(output_text):
    match = re.search(r"\[.*\]", output_text, re.DOTALL)
    if not match:
        return []
    try:
        tags = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    if not isinstance(tags, list):
        return []
    return [t.strip().lower() for t in tags if isinstance(t, str) and t.strip()]


def build_wholedoc_subset(docs, out_path):
    if os.path.exists(out_path):
        print(f"Found existing {out_path}, skipping.")
        return
    with open(out_path, "w") as f:
        for doc in docs:
            f.write(json.dumps(doc) + "\n")
    print(f"Wrote {len(docs)} whole-doc rows to {out_path}")


def build_block_subset(docs, out_path, bpe):
    if os.path.exists(out_path):
        print(f"Found existing {out_path}, skipping.")
        return
    n_blocks = 0
    with open(out_path, "w") as f:
        for doc in docs:
            ids = bpe.encode(doc["text"]).ids
            block_idx = -1
            for block_idx, start in enumerate(range(0, len(ids), BLOCK_LEN)):
                block_ids = ids[start : start + BLOCK_LEN]
                excerpt = bpe.decode(block_ids)
                prompt = BLOCK_PROMPT_TEMPLATE.format(document=doc["text"], excerpt=excerpt)
                tags = parse_tags(call_ollama(prompt))
                f.write(
                    json.dumps(
                        {"chunk_id": f"{doc['chunk_id']}_{block_idx}", "text": excerpt, "tags": tags}
                    )
                    + "\n"
                )
                n_blocks += 1
            print(f"  doc {doc['chunk_id']}: {block_idx + 1} blocks tagged ({n_blocks} total so far)")
    print(f"Wrote {n_blocks} block rows to {out_path}")


def tag_stats(tags_path):
    n_rows, n_instances, unique = 0, 0, set()
    for line in open(tags_path):
        row = json.loads(line)
        n_rows += 1
        for t in row["tags"]:
            n_instances += 1
            norm = normalize_tag(t)
            if norm:
                unique.add(norm)
    return {"n_rows": n_rows, "n_instances": n_instances, "n_unique": len(unique)}


def summarize_concepts(concepts_path):
    concepts = json.load(open(concepts_path))
    sizes = sorted(len(c["member_tags"]) for c in concepts)
    return concepts, sizes


def write_report(whole_stats, block_stats, k_whole, k_block, whole_path, block_path):
    lines = []

    def log(s=""):
        print(s)
        lines.append(s)

    log("=" * 100)
    log(f"Input tag pools ({N_SAMPLE_DOCS} documents each, SAME documents in both arms)")
    log("-" * 100)
    log(f"whole-doc : {whole_stats['n_rows']} rows, {whole_stats['n_instances']} tag instances, "
        f"{whole_stats['n_unique']} unique normalized tags -> k={k_whole}")
    log(f"block     : {block_stats['n_rows']} rows, {block_stats['n_instances']} tag instances, "
        f"{block_stats['n_unique']} unique normalized tags -> k={k_block}")

    for name, path in [("WHOLE-DOC", whole_path), ("BLOCK", block_path)]:
        concepts, sizes = summarize_concepts(path)
        log()
        log("=" * 100)
        log(f"{name} concept library: {len(concepts)} concepts after clustering + dedup")
        if sizes:
            log(f"member_tags per concept: min={sizes[0]} median={sizes[len(sizes) // 2]} max={sizes[-1]}")
        log("-" * 100)
        for c in sorted(concepts, key=lambda c: -len(c["member_tags"]))[:20]:
            sample_tags = c["member_tags"][:8]
            log(f"  [{len(c['member_tags']):>3} tags] {c['label']!r} -- {c['description']}")
            log(f"      e.g. {sample_tags}")

    os.makedirs("reports", exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        f.write("\n".join(lines))
    print(f"\nWrote comparison report to {REPORT_PATH}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    docs = []
    with open(os.path.join(DATA_DIR, "tags.jsonl")) as f:
        for line in f:
            docs.append(json.loads(line))
            if len(docs) >= N_SAMPLE_DOCS:
                break
    print(f"Loaded {len(docs)} sample documents.")

    wholedoc_tags_path = os.path.join(OUT_DIR, "tags_wholedoc_subset.jsonl")
    block_tags_path = os.path.join(OUT_DIR, "tags_block_subset.jsonl")

    build_wholedoc_subset(docs, wholedoc_tags_path)

    print(f"Loading tokenizer and tagging {len(docs)} documents' 32-token blocks with {TAG_MODEL}...")
    bpe = Tokenizer.from_file(os.path.join(DATA_DIR, "tokenizer.json"))
    build_block_subset(docs, block_tags_path, bpe)

    whole_stats = tag_stats(wholedoc_tags_path)
    block_stats = tag_stats(block_tags_path)
    k_whole = max(10, round(whole_stats["n_unique"] / TAGS_PER_CLUSTER_TARGET))
    k_block = max(10, round(block_stats["n_unique"] / TAGS_PER_CLUSTER_TARGET))
    print(f"k_whole={k_whole}  k_block={k_block} "
          f"(target ~{TAGS_PER_CLUSTER_TARGET} tags/cluster, calibrated from the real 4939-doc/k=150 run)")

    concepts_whole_path = os.path.join(OUT_DIR, "concepts_wholedoc_subset.json")
    concepts_block_path = os.path.join(OUT_DIR, "concepts_block_subset.json")

    print("Clustering whole-doc tags (build_concepts, unmodified pipeline code)...")
    build_concepts(wholedoc_tags_path, concepts_whole_path, k=k_whole, device="cpu")
    print("Clustering block tags (build_concepts, unmodified pipeline code)...")
    build_concepts(block_tags_path, concepts_block_path, k=k_block, device="cpu")

    write_report(whole_stats, block_stats, k_whole, k_block, concepts_whole_path, concepts_block_path)


if __name__ == "__main__":
    main()
