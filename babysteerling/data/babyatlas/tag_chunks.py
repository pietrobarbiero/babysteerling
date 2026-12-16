"""Stage 1: sample documents from a raw text corpus and LLM-tag each with free-form concept tags.

The high-recall step: cast a wide net of raw, possibly redundant tags per document. Stage 2
(build_concepts) turns this noisy tag pool into a clean concept library, so overlapping or
overly specific tags here are fine, expected even.

Assumes one text file, documents separated by a delimiter (e.g. TinyStories's "<|endoftext|>"),
short enough that one document = one chunk. Corpus, delimiter, and prompt are all parameters;
see experiments/configs/corpus/ for how a Hydra caller picks them.
"""

import hashlib
import json
import os
import random
import re

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_PROMPT_TEMPLATE = (
    "Read the short children's story below and list 5 to 10 free-form tags describing it: "
    "its characters, setting, theme or moral, plot events, and tone. "
    "Respond with ONLY a JSON array of short lowercase tag strings, no other text.\n\n"
    "Story:\n{document}\n\nTags:"
)

BLOCK_PROMPT_TEMPLATE = (
    "Read the following short excerpt from a children's story and list 1 to 5 free-form tags "
    "describing whatever characters, setting, theme, plot event, or tone are evidenced within "
    "it. If the excerpt is too generic/transitional to support any specific tag, respond with "
    "an empty JSON array. Respond with ONLY a JSON array of short lowercase tag strings, no "
    "other text.\n\nExcerpt:\n{excerpt}\n\nTags:"
    # no full-document context: (1) repeating the whole document in every one of its blocks'
    # prompts blew up total prompt-token volume at real corpus scale (confirmed: this alone made
    # the full 5000-doc run impractically slow), and (2) the small-scale prototype had already
    # found that context leaked the story's overall themes into every block's tags anyway
)


def _iter_documents(input_path, delimiter, read_size=1024 * 1024):
    """Read documents one at a time without loading the whole corpus into RAM."""
    if not delimiter:
        raise ValueError("document delimiter must be a non-empty string")

    # Keep the final piece in case it continues in the next chunk.
    with open(input_path, "r", encoding="utf-8") as f:
        remainder = ""
        while chunk := f.read(read_size):
            pieces = (remainder + chunk).split(delimiter)
            remainder = pieces.pop()
            for piece in pieces:
                document = piece.strip()
                if document:
                    yield document

        document = remainder.strip()
        if document:
            yield document


def load_documents(input_path, num_documents, delimiter="<|endoftext|>", seed=1337):
    """Sample documents uniformly while keeping only ``num_documents`` in memory."""
    if num_documents < 0:
        raise ValueError("num_documents must be non-negative")
    if num_documents == 0:
        return []

    rng = random.Random(seed)
    reservoir = []
    documents_seen = 0
    for document in _iter_documents(input_path, delimiter):
        documents_seen += 1
        if len(reservoir) < num_documents:
            reservoir.append(document)
            continue

        # Pick a position among all documents seen so far. Replace only if it is in
        # the reservoir, giving every document an equal chance of being selected.
        replacement_index = rng.randrange(documents_seen)
        if replacement_index < num_documents:
            reservoir[replacement_index] = document

    # Randomize the sampled order reproducibly.
    rng.shuffle(reservoir)
    return reservoir


def parse_tags(output_text, allow_empty=False):
    """Pull the JSON array of tags out of a (possibly noisy) LLM completion. allow_empty=True
    (block mode) treats a successfully-parsed empty array as a real "no concept here" answer,
    not a parse failure -- doc mode keeps conflating the two, since a whole document really
    should always have some tag."""
    match = re.search(r"\[.*\]", output_text, re.DOTALL)
    if not match:
        return None
    try:
        tags = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
        return None
    tags = [t.strip().lower() for t in tags if t.strip()]
    return tags if allow_empty else (tags or None)


def _split_into_blocks(documents, block_len, tokenizer_path):
    """One tagging item per token-aligned block, carrying doc_id/block_idx/doc_text so
    tokenize_dataset() can later regroup blocks back under their parent document."""
    bpe = Tokenizer.from_file(tokenizer_path)
    items = []
    for doc_id, document in enumerate(documents):
        ids = bpe.encode(document).ids
        for block_idx, start in enumerate(range(0, len(ids), block_len)):
            excerpt = bpe.decode(ids[start : start + block_len])
            items.append(
                {
                    "context": document,
                    "excerpt": excerpt,
                    "doc_id": doc_id,
                    "block_idx": block_idx,
                    "doc_text": document,
                }
            )
    return items


def _progress_fingerprint(**kwargs):
    """Identifies which run a .progress file belongs to, so a config change (different
    num_documents/seed/block_len) can't be silently resumed against a stale item list."""
    return hashlib.sha256(json.dumps(kwargs, sort_keys=True).encode()).hexdigest()[:16]


def tag_chunks(
    input_path,
    output_path,
    num_documents=5000,
    document_delimiter="<|endoftext|>",
    prompt_template=DEFAULT_PROMPT_TEMPLATE,
    model_name="Qwen/Qwen2.5-1.5B-Instruct",
    batch_size=16,
    max_new_tokens=150,
    seed=1337,
    device=None,
    block_len=None,
    tokenizer_path=None,
):
    """Samples `num_documents` documents from `input_path`, LLM-tags each with free-form concept
    tags, and writes one JSON line per successfully-tagged document (or block) to `output_path`.

    `prompt_template` must contain a `{document}` placeholder; override it for corpora that
    don't fit the default "children's story" framing.

    block_len (requires tokenizer_path): tags fixed-size token blocks instead of whole documents
    -- matches the bottleneck's concept OR-aggregation block size, so ground-truth concept
    presence is meaningful at the same granularity the model is trained/scored at, instead of
    being asserted for an entire (possibly 1000+ token) document. Each block's row additionally
    carries doc_id/block_idx/doc_text for tokenize_dataset() to regroup.

    Resumable: a killed/interrupted run picks back up from its last completed batch (tracked in
    a `{output_path}.progress` sidecar) instead of restarting or silently treating a truncated
    file as complete. Idempotent: skips entirely once every item is tagged.
    """
    device = device or (
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )

    print("Loading documents...")
    documents = load_documents(
        input_path, num_documents, delimiter=document_delimiter, seed=seed
    )
    print(f"Sampled {len(documents)} documents.")

    if block_len is not None:
        items = _split_into_blocks(documents, block_len, tokenizer_path)
        prompt_template = BLOCK_PROMPT_TEMPLATE
        print(f"Split into {len(items)} blocks of <= {block_len} tokens.")
    else:
        items = [{"context": d, "excerpt": d} for d in documents]

    progress_path = output_path + ".progress"
    fingerprint = _progress_fingerprint(
        num_documents=num_documents, seed=seed, block_len=block_len,
        document_delimiter=document_delimiter, n_items=len(items),
    )
    start_idx = 0
    if os.path.exists(progress_path):
        with open(progress_path) as f:
            saved = json.load(f)
        if saved.get("fingerprint") == fingerprint:
            start_idx = saved["n_done"]
        else:
            print("Progress file doesn't match these run parameters, starting over.")

    if start_idx == 0 and os.path.exists(output_path):
        os.remove(output_path)
    if start_idx >= len(items):
        print(f"Found existing {output_path}, already fully tagged, skipping.")
        return
    if start_idx > 0:
        print(f"Resuming from item {start_idx}/{len(items)}.")

    print(f"Loading {model_name} on {device}...")
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
    # left padding so every sequence in a batch ends at the same position,
    # letting us slice out just the generated continuation below
    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    model.to(device)
    model.eval()

    num_failed = 0
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "a" if start_idx > 0 else "w", encoding="utf-8") as out_f:
        for batch_start in range(start_idx, len(items), batch_size):
            batch = items[batch_start : batch_start + batch_size]
            # build one chat-formatted prompt per item, batched for throughput
            prompts = [
                tok.apply_chat_template(
                    [
                        {
                            "role": "user",
                            "content": prompt_template.format(
                                document=item["context"], excerpt=item["excerpt"]
                            ),
                        }
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for item in batch
            ]
            inputs = tok(
                prompts, return_tensors="pt", padding=True, truncation=True
            ).to(device)

            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )

            # strip the (left-padded) prompt tokens, keep only the generated continuation
            new_tokens = output_ids[:, inputs["input_ids"].shape[1] :]
            completions = tok.batch_decode(new_tokens, skip_special_tokens=True)

            for i, (item, completion) in enumerate(zip(batch, completions)):
                tags = parse_tags(completion, allow_empty=block_len is not None)
                if tags is None:
                    num_failed += 1
                    continue
                chunk_id = batch_start + i
                row = {"chunk_id": chunk_id, "text": item["excerpt"], "tags": tags}
                if "doc_id" in item:
                    row.update(
                        doc_id=item["doc_id"],
                        block_idx=item["block_idx"],
                        doc_text=item["doc_text"],
                    )
                out_f.write(json.dumps(row) + "\n")
            out_f.flush()

            n_done = min(batch_start + batch_size, len(items))
            with open(progress_path, "w") as pf:
                json.dump({"n_done": n_done, "fingerprint": fingerprint}, pf)
            print(f"Tagged {n_done}/{len(items)} items ({num_failed} failed so far)")

    print(f"Done. {num_failed}/{len(items) - start_idx} items failed to parse and were skipped.")
    print(f"Wrote tags to {output_path}")
