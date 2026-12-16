"""Prototype only -- touches no pipeline code or saved data under lab/data/.

Compares the current Atlas tagging granularity (one LLM tag-call per whole story, see
babysteerling/data/babyatlas/tag_chunks.py) against tagging fixed-size ~32-token sub-chunks of
the same stories (block size matching DLM's diff_block_len) instead. For each sampled story:
prints the existing whole-story tags (from lab/data/tags.jsonl, already on disk) next to fresh
tags for each of its fixed-size sub-blocks, so the two approaches can be eyeballed side by side
before deciding whether to rebuild the dataset around block-level tagging.

Reuses tag_chunks.py's own model loading + tag parsing so this is an apples-to-apples comparison
against the real pipeline, just with a different prompt/span. Writes a plain-text report to
lab/reports/ -- nothing under lab/data/ is read-write touched beyond the existing tags.jsonl.
"""
import json
import os

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer

from babysteerling.data.babyatlas.tag_chunks import parse_tags

BLOCK_LEN = 32  # matches configs/model/backbone/dlm.yaml's diff_block_len
N_SAMPLE_STORIES = 3
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"  # same as atlas.tagging_model
MAX_NEW_TOKENS = 80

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


def load_sample_stories(path, n):
    stories = []
    with open(path) as f:
        for line in f:
            stories.append(json.loads(line))
            if len(stories) >= n:
                break
    return stories


def tag_one(model, tok, device, prompt_text):
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": prompt_text}], tokenize=False, add_generation_prompt=True
    )
    inputs = tok(prompt, return_tensors="pt", truncation=True).to(device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, pad_token_id=tok.pad_token_id
        )
    completion = tok.decode(output_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    return parse_tags(completion)


def main():
    # MPS hits a hard LLVM matmul-shape crash on this model/prompt shape (unrelated to our
    # change -- same class of MPS flakiness CLAUDE.md documents elsewhere); CPU avoids it and
    # this prototype is small enough (a handful of short generations) that CPU is fine.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {MODEL_NAME} on {device}...")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.bfloat16 if device in ("cuda", "mps") else torch.float32
    )
    model.to(device)
    model.eval()

    bpe = Tokenizer.from_file("data/tokenizer.json")
    stories = load_sample_stories("data/tags.jsonl", N_SAMPLE_STORIES)

    lines = []

    def log(s=""):
        print(s)
        lines.append(s)

    for story in stories:
        text, old_tags = story["text"], story["tags"]
        ids = bpe.encode(text).ids
        log("=" * 100)
        log(f"chunk_id={story['chunk_id']}  ({len(ids)} tokens, {len(ids) // BLOCK_LEN + 1} blocks)")
        log(f"EXISTING whole-story tags: {old_tags}")
        log("-" * 100)

        for block_idx, start in enumerate(range(0, len(ids), BLOCK_LEN)):
            block_ids = ids[start : start + BLOCK_LEN]
            excerpt = bpe.decode(block_ids)
            prompt_text = BLOCK_PROMPT_TEMPLATE.format(document=text, excerpt=excerpt)
            new_tags = tag_one(model, tok, device, prompt_text)
            log(f"  block {block_idx} (tok {start}-{start + len(block_ids)}): {excerpt!r}")
            log(f"    -> new block-level tags: {new_tags}")
        log()

    os.makedirs("reports", exist_ok=True)
    out_path = "reports/fixed_chunk_tagging_prototype.txt"
    with open(out_path, "w") as f:
        f.write("\n".join(lines))
    print(f"\nWrote comparison report to {out_path}")


if __name__ == "__main__":
    main()
