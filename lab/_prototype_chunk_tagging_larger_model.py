"""Prototype only -- touches no pipeline code or saved data under lab/data/. Extends
_prototype_fixed_chunk_tagging.py's comparison with two more candidates, both already-established
patterns elsewhere in this project (not new infrastructure):

1. A larger local model (qwen3:8b via Ollama) as the block-level tagger, instead of the small
   Qwen2.5-1.5B used by the real tag_chunks.py pipeline -- does more capacity reduce the
   context-leakage problem found in the first prototype (global story themes bleeding into
   excerpt-specific tags)?
2. An LLM-judge filter pass over the small model's own candidate tags (same pattern as
   babysteerling/data/babyatlas/filter_lifted_tokens.py's semantic-coherence filter): ask a judge
   "which of these candidate tags are actually evidenced by THIS excerpt alone, not just the
   story's overall themes" and keep only what survives.

Reads the first prototype's already-generated report (reports/fixed_chunk_tagging_prototype.txt)
instead of re-running the small model, so this only pays for the two new candidates' calls.
"""
import ast
import json
import re

import requests

OLLAMA_HOST = "http://localhost:11434"
LARGE_MODEL = "qwen3:8b"  # same model filter_lifted_tokens.py already uses for judging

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

JUDGE_PROMPT_TEMPLATE = (
    "Below is a short excerpt from a children's story, followed by a list of candidate tags "
    "generated for it. Some tags may actually describe the story's OVERALL themes rather than "
    "something specifically evidenced within THIS excerpt alone.\n\n"
    "Excerpt:\n{excerpt}\n\n"
    "Candidate tags: {tag_list}\n\n"
    "Return ONLY the tags that are CLEARLY and DIRECTLY evidenced by the text of THIS excerpt "
    "itself (not just related to the story's broader themes). Respond with ONLY a JSON array "
    "of the selected tags, copied exactly as they appear above, no other text."
)


def call_ollama(prompt_text, model=LARGE_MODEL, timeout=180):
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


def parse_json_array(completion):
    match = re.search(r"\[.*\]", completion, re.DOTALL)
    if not match:
        return None
    try:
        arr = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(arr, list) or not all(isinstance(x, str) for x in arr):
        return None
    return arr


def load_prototype_report(path):
    """Re-parses the first prototype's plain-text report back into structured rows -- avoids
    re-running the small model, since we only need its already-generated candidate tags here.
    """
    stories = []
    story = None
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if m := re.match(r"chunk_id=(\d+)\s+\((\d+) tokens", line):
                story = {"chunk_id": int(m.group(1)), "blocks": []}
                stories.append(story)
            elif m := re.match(r"EXISTING whole-story tags: (\[.*\])", line):
                story["old_tags"] = ast.literal_eval(m.group(1))
            elif m := re.match(r"\s+block (\d+) .*?: (.+)$", line):
                story["blocks"].append({"block_idx": int(m.group(1)), "excerpt": ast.literal_eval(m.group(2))})
            elif m := re.match(r"\s+-> new block-level tags: (\[.*\]|None)", line):
                story["blocks"][-1]["small_model_tags"] = ast.literal_eval(m.group(1))
    return stories


def load_full_text(tags_path, chunk_id):
    with open(tags_path) as f:
        for line in f:
            row = json.loads(line)
            if row["chunk_id"] == chunk_id:
                return row["text"]
    raise KeyError(chunk_id)


def main():
    stories = load_prototype_report("reports/fixed_chunk_tagging_prototype.txt")
    lines = []

    def log(s=""):
        print(s)
        lines.append(s)

    for story in stories:
        full_text = load_full_text("data/tags.jsonl", story["chunk_id"])
        log("=" * 100)
        log(f"chunk_id={story['chunk_id']}")
        log(f"EXISTING whole-story tags: {story['old_tags']}")
        log("-" * 100)

        for block in story["blocks"]:
            excerpt = block["excerpt"]
            small_tags = block["small_model_tags"] or []
            log(f"  block {block['block_idx']}: {excerpt!r}")
            log(f"    small model (qwen2.5-1.5b) tags : {small_tags}")

            # Candidate 1: larger model as the generator, same prompt/excerpt.
            large_prompt = BLOCK_PROMPT_TEMPLATE.format(document=full_text, excerpt=excerpt)
            large_tags = parse_json_array(call_ollama(large_prompt))
            log(f"    larger model (qwen3:8b) tags    : {large_tags}")

            # Candidate 2: LLM-judge filter over the small model's own candidate tags.
            if small_tags:
                judge_prompt = JUDGE_PROMPT_TEMPLATE.format(
                    excerpt=excerpt, tag_list=", ".join(small_tags)
                )
                judged = parse_json_array(call_ollama(judge_prompt))
                judged = [t for t in (judged or []) if t in small_tags]  # keep only real matches
            else:
                judged = []
            log(f"    small model tags, judge-filtered: {judged}")
        log()

    out_path = "reports/fixed_chunk_tagging_prototype_larger_and_judge.txt"
    with open(out_path, "w") as f:
        f.write("\n".join(lines))
    print(f"\nWrote comparison report to {out_path}")


if __name__ == "__main__":
    main()
