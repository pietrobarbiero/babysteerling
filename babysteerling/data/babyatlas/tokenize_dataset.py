"""Stage 4: tokenize concept-annotated chunks and align concept IDs to document token spans.

Produces the two artifacts babysteerling.data.utils.load_dataset() expects: a single
concatenated token tensor, and a per-document record of where each document's tokens live in
that tensor plus its ground-truth concept ids.
"""

import json
import os

import torch
from tokenizers import Tokenizer


def tokenize_dataset(
    chunk_concepts_path,
    tokenizer_path,
    tokens_output_path,
    concepts_output_path,
    boundary_token="<|endoftext|>",
    block_len=None,
):
    """Tokenizes each concept-annotated chunk (from assign_concepts()) and records its token
    span in the concatenated stream, so per-document concept labels can be looked up later
    without re-parsing text.

    `boundary_token` must be the same token prepare.train_tokenizer() was given: it's appended
    after every chunk to mark its boundary, independent of whatever `document_delimiter` each
    source's raw text used.

    block_len: rows carrying doc_id/block_idx/doc_text (tag_chunks()'s block mode) are grouped
    back under their parent document -- one real boundary token per document, not one per block,
    with each block instead getting its own [start, end) sub-span and its own concept_ids inside
    that single document span. Rows without doc_id (e.g. assign_concepts()'s scale-up rows) are
    still treated as their own whole-document chunk, same as when block_len is None.

    Idempotent: skips if both output paths already exist.
    """
    if os.path.exists(tokens_output_path) and os.path.exists(concepts_output_path):
        print(
            f"Found existing {tokens_output_path} and {concepts_output_path}, skipping tokenization."
        )
        return

    print(f"Loading tokenizer from {tokenizer_path}...")
    tok = Tokenizer.from_file(tokenizer_path)
    eot_id = tok.token_to_id(boundary_token)

    print(f"Tokenizing chunks from {chunk_concepts_path}...")
    with open(chunk_concepts_path, "r", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]

    all_ids = []
    doc_records = []

    def _append_whole(chunk):
        ids = tok.encode(chunk["text"]).ids + [eot_id]
        start = len(all_ids)
        all_ids.extend(ids)
        doc_records.append(
            {
                "chunk_id": chunk["chunk_id"],
                "start": start,
                "end": len(all_ids),
                "concept_ids": chunk["concept_ids"],
            }
        )

    if block_len is None:
        for chunk in chunks:
            _append_whole(chunk)
    else:
        by_doc = {}
        for chunk in chunks:
            if "doc_id" in chunk:
                by_doc.setdefault(chunk["doc_id"], []).append(chunk)
            else:
                _append_whole(chunk)

        for blocks in by_doc.values():
            blocks.sort(key=lambda b: b["block_idx"])
            doc_ids = tok.encode(blocks[0]["doc_text"]).ids
            doc_start = len(all_ids)
            all_ids.extend(doc_ids)
            all_ids.append(eot_id)
            for block in blocks:
                lo = block["block_idx"] * block_len
                hi = min(lo + block_len, len(doc_ids))
                doc_records.append(
                    {
                        "chunk_id": block["chunk_id"],
                        "start": doc_start + lo,
                        "end": doc_start + hi,
                        "concept_ids": block["concept_ids"],
                    }
                )

    tokens = torch.tensor(all_ids, dtype=torch.long)
    os.makedirs(os.path.dirname(tokens_output_path) or ".", exist_ok=True)
    torch.save(tokens, tokens_output_path)
    torch.save(doc_records, concepts_output_path)

    print(f"Tokenized {len(doc_records)} record(s) into {len(tokens)} tokens.")
    print(f"Wrote token tensor to {tokens_output_path}")
    print(f"Wrote concept alignment to {concepts_output_path}")
