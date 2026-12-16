"""LLM semantic-coherence filter over compute_lifted_tokens' G^2-significant candidates.

G^2 flags tokens over-represented in a concept's docs -- real but purely distributional, so it
can't tell a concept-specific word from a generic one weakly over-represented across many
concepts (pronouns, BPE fragments). An LLM reading the words next to the concept's label can.

One shot per concept, full candidate list in, words out (not indices -- tried indices for shorter
generation, hurt quality badly: the model stopped filtering). Every returned word is checked
against the candidate set before being trusted.

Uses Ollama's native /api/chat, not the OpenAI-compat one: compat ignores "think": False for
qwen3 (reasoning stays on, 100s+/call); native honors it. Concepts run concurrently via a thread
pool -- confirmed Ollama serves several requests in parallel (~4x on this machine).
"""

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

DEFAULT_PROMPT_TEMPLATE = (
    "Below is a concept and a list of candidate words statistically associated with it (found "
    "by comparing how often each word appears in stories tagged with this concept vs. the rest "
    "of the corpus). Some are genuinely, clearly related; others are noise -- generic words "
    "(pronouns, articles, connectives), coincidental associations, character names, or "
    "fragments that are not complete words.\n\n"
    'Concept: "{label}" -- {description}\n\n'
    "Candidate words:\n{word_list}\n\n"
    "Return ONLY the words from the list that are CLEARLY and DIRECTLY related to the concept "
    '"{label}" on their own. Exclude anything generic, loosely related, a proper name, or not a '
    "real word.\n\n"
    "Respond with ONLY a JSON array of the selected words, copied exactly as they appear above, "
    "no other text."
)


def _call_ollama(prompt_text, model, host, timeout):
    resp = requests.post(
        f"{host}/api/chat",
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt_text}],
            "stream": False,
            "think": False,  # compat endpoint ignores this; native honors it
            "options": {"temperature": 0.0},
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def _parse_words(completion):
    match = re.search(r"\[.*\]", completion, re.DOTALL)
    if not match:
        return None
    try:
        words = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(words, list) or not all(isinstance(w, str) for w in words):
        return None
    return words


def _filter_one(concept_id, token_ids, concept, decode_fn, prompt_template, model, host, timeout, max_retries):
    pairs = [(tid, decode_fn([tid]).strip()) for tid in token_ids]
    pairs = [(tid, w) for tid, w in pairs if any(ch.isalpha() for ch in w)]  # drop non-words
    if not pairs:
        return concept_id, []

    word_to_id = {w: tid for tid, w in pairs}  # dupes: last id wins
    words = list(word_to_id)
    prompt_text = prompt_template.format(
        label=concept["label"], description=concept.get("description", ""),
        word_list=", ".join(words),
    )

    for attempt in range(max_retries):
        try:
            completion = _call_ollama(prompt_text, model, host, timeout)
        except requests.RequestException:
            continue
        returned = _parse_words(completion)
        if returned is None:
            continue
        matched = [w for w in returned if w in word_to_id]
        if returned and not matched:
            continue  # nothing matched -- model drifted from exact copies, retry
        kept = list(dict.fromkeys(matched))  # dedupe, keep order
        return concept_id, [word_to_id[w] for w in kept]

    return concept_id, [tid for tid, _ in pairs]  # fail open: keep full candidate list


def filter_lifted_tokens(
    lifted_tokens,
    concepts,
    decode_fn,
    output_path=None,
    prompt_template=DEFAULT_PROMPT_TEMPLATE,
    model="qwen3:8b",
    host="http://localhost:11434",
    max_retries=3,
    timeout=180,
    max_workers=6,
):
    """Keeps only the subset of each concept's lifted_tokens[concept_id] an LLM judges clearly,
    directly semantically related to that concept's label/description. One LLM call per concept,
    up to max_workers concurrently.

    lifted_tokens: {concept_id: [token_id, ...]}, meant to be compute_lifted_tokens' output with
    only the significance gate (p_value) applied -- no specificity_p_value/frequency_tail_p/top_k.
    concepts: the concept library (list of {"concept_id", "label", "description", ...}).
    decode_fn: token id -> string piece.

    Idempotent: skips if output_path already exists.
    """
    if output_path and os.path.exists(output_path):
        print(f"Found {output_path}, skipping.")
        with open(output_path, "r", encoding="utf-8") as f:
            return {int(k): v for k, v in json.load(f).items()}

    concept_by_id = {c["concept_id"]: c for c in concepts}
    filtered = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(
                _filter_one, cid, toks, concept_by_id[cid], decode_fn,
                prompt_template, model, host, timeout, max_retries,
            ): cid
            for cid, toks in lifted_tokens.items()
        }
        for done, future in enumerate(as_completed(futures), 1):
            concept_id, kept_ids = future.result()
            filtered[concept_id] = kept_ids
            label = concept_by_id[concept_id]["label"]
            print(f"[{done}/{len(futures)}] {label!r}: {len(lifted_tokens[concept_id])} -> {len(kept_ids)}")

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump({str(k): v for k, v in filtered.items()}, f, indent=2)
        print(f"Wrote {output_path}")

    return filtered
