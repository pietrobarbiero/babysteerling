"""Computes per-concept "lifted" tokens: vocabulary tokens most associated with a concept.

Two selectable metrics (compute_lifted_tokens' `metric` param):
  "lift" (Section 4.4's original metric): lift(w, c) = P(w|c) / P(w), token frequency within a
      concept's documents vs. corpus-wide frequency. Simple, but sample-size-blind: a token with
      a handful of coincidental occurrences can outrank one with thousands of consistent ones,
      since it's a raw ratio with no notion of how much evidence supports it.
  "log_likelihood" (default): Dunning's log-likelihood ratio / G-test (Dunning 1993), the
      standard "keyness" statistic in corpus linguistics for exactly this word-vs-reference-
      corpus over-representation question. Scales with the amount of data behind the estimate,
      so it doesn't confuse a small-sample fluke for a robust association the way raw lift does.

Used by babysteerling.steering as the token-level attribution signal: a token in a document
already tagged with concept c counts as "attributed" to c if it's one of c's lifted tokens.
Built entirely from data the pipeline already produces, no new LLM-tagging stage needed.
"""

import bisect
import json
import math
import os
from collections import Counter

import torch


def _log_likelihood_ratio(count, concept_total, corpus_count, total_tokens):
    """G-test / Dunning's log-likelihood ratio for token `count` occurrences within a concept's
    `concept_total` tokens, against `corpus_count` occurrences in `total_tokens` corpus-wide: the
    2x2 contingency table of (token vs. not-token) x (this concept vs. rest of corpus), summed
    observed*log(observed/expected) over all four cells. Magnitude only -- doesn't carry the
    sign of the association (see compute_lifted_tokens' lift>1 gate)."""
    a = count
    b = corpus_count - count
    c = concept_total - count
    d = (total_tokens - concept_total) - b
    n = a + b + c + d

    def term(o, e):
        return o * math.log(o / e) if o > 0 else 0.0

    e_a = (a + b) * (a + c) / n
    e_b = (a + b) * (b + d) / n
    e_c = (c + d) * (a + c) / n
    e_d = (c + d) * (b + d) / n
    return 2 * (term(a, e_a) + term(b, e_b) + term(c, e_c) + term(d, e_d))


def _chi2_1dof_sf(g2):
    """P(chi2_1 > g2): chi-square with 1 degree of freedom is the distribution of a squared
    standard normal, so its survival function has the closed form erfc(sqrt(g2/2)) -- exact to
    float precision, no scipy dependency needed for just this one degree of freedom."""
    return math.erfc(math.sqrt(max(g2, 0.0) / 2))


def _drop_empirical_tail(candidates, value_of, low_p=None, high_p=None):
    """Hard-drops any token (from every concept's candidate dict, wherever it still appears) whose
    value lands in the bottom `low_p` or top `high_p` fraction of the *empirical* distribution of
    `value_of(token_id)` across every token still present in `candidates` -- a rank-based cutoff
    against the other surviving tokens, not an absolute threshold, so it needs no assumption about
    value_of's scale or a theoretical null for it. Used sequentially: each call only sees whatever
    the previous stage left behind, not the original unfiltered pool."""
    if low_p is None and high_p is None:
        return candidates
    token_ids = {tid for scored in candidates.values() for tid in scored}
    values = sorted(value_of(tid) for tid in token_ids)
    n = len(values)

    drop = set()
    for tid in token_ids:
        v = value_of(tid)
        if low_p is not None and bisect.bisect_right(values, v) / n < low_p:
            drop.add(tid)  # fraction of tokens at or below v is small -> v is in the low tail
        if high_p is not None and (n - bisect.bisect_left(values, v)) / n < high_p:
            drop.add(tid)  # fraction of tokens at or above v is small -> v is in the high tail
    return {
        concept_id: {tid: s for tid, s in scored.items() if tid not in drop}
        for concept_id, scored in candidates.items()
    }


def compute_lifted_tokens(
    tokens_path,
    doc_records_path,
    output_path=None,
    top_k=50,
    min_support=5,
    metric="log_likelihood",
    direction="positive",
    p_value=None,
    word_start_token_ids=None,
    specificity_reweight=False,
    specificity_p_value=None,
    frequency_tail_p=None,
):
    """Ranks vocabulary tokens per concept by `metric` (see module docstring): "lift" (Section
    4.4's original P(w|c)/P(w) ratio) or "log_likelihood" (default -- Dunning's log-likelihood
    ratio, robust to the small-sample noise raw lift is prone to).

    p_value (metric="log_likelihood" only): G^2 is asymptotically chi-square distributed with 1
    degree of freedom under the null of independence (token and concept membership unrelated), so
    it doubles as a significance test, not just a ranking score. If set, a token must clear this
    significance threshold to be kept at all, on top of (not instead of) the top_k cap -- without
    it, top_k alone will always fill its quota with whatever's highest-ranked even when nothing
    clears chance, which is what let a small vocab (relative to the concept count) produce heavily
    overlapping, near-saturated lifted-token sets. No multiple-testing correction applied here:
    pass an already-corrected threshold (e.g. Bonferroni: target_alpha / n_tests) if needed.

    word_start_token_ids: if given, restricts candidates to this set of token ids before any
    scoring -- meant for dropping BPE continuation pieces that can't carry meaning on their own
    (e.g. a GPT2-style byte-level BPE vocab marks a word-start piece with a leading 'Ġ'; pass
    {id for id, piece in tokenizer.get_vocab().items() if piece.startswith('Ġ')}).

    specificity_reweight: if True, re-ranks each concept's surviving candidates (after the gates
    above, before top_k truncation) by score * log(n_concepts / n_concepts_this_token_passed_for)
    -- an IDF-style penalty: a token clearing every per-concept gate for most of the library isn't
    concept-specific, it's just common (pronouns, repeated character names), so its reach across
    *other* concepts counts against it. Requires non-negative scores to order correctly, so it's
    rejected for metric="lift", direction="negative" (score is negated there, see below) --
    use metric="log_likelihood" (magnitude-only, always non-negative) instead.

    specificity_p_value: hard-drops a token (from every concept, before top_k) if its breadth --
    the number of concepts it passes the gates above for -- lands in the most extreme tail of the
    *empirical* distribution of breadths across all candidate tokens, below this tail-probability.
    Deliberately empirical, not a theoretical chance model: this corpus is small enough that real
    (if weak) cross-concept correlation is pervasive, not sampling noise -- at p_value=0.01, the
    median token already clears per-concept significance for ~10/142 concepts, which a
    Binomial(n_concepts, p_value) chance-model would call absurdly significant (p~2e-6) for a
    totally typical token. Ranking each token's breadth against every other token's breadth
    sidesteps needing a chance model at all, and is exactly where generic words (pronouns,
    articles) show up: in the extreme tail of the breadth distribution, not the chance tail.
    Applied sequentially, after the per-concept gates above and before frequency_tail_p: only
    tokens that were already significant for *some* concept get breadth-filtered at all.

    frequency_tail_p: a second, separate empirical tail-drop (see specificity_p_value for the
    mechanism), this time on each surviving token's raw corpus-wide frequency, both tails at once
    -- too rare (coincidental noise, stray BPE pieces) and too common (whatever generic words
    specificity_p_value didn't already catch). Sequential: ranks only the tokens specificity_p_value
    left behind, not the original pool. Caution -- checked empirically on this corpus: frequency
    alone doesn't cleanly separate BPE fragments from genuinely rare content words (e.g. 'owl'
    sits at a lower corpus-frequency percentile than several junk fragments), so a low-end cut
    here will likely take out some real rare words along with the noise; there's no threshold
    that gets only one and not the other.

    direction="positive" (default): tokens over-represented in the concept's documents (lift > 1)
    -- "lifted" tokens proper. direction="negative": tokens under-represented instead (lift < 1,
    ranked by ascending lift for metric="lift", or by log-likelihood magnitude for
    metric="log_likelihood" -- same small-sample-noise problem applies in reverse here: a token
    with only a handful of total occurrences can look strongly avoided by lift alone just by
    chance, the same way a token with a handful of coincidental occurrences can look strongly
    lifted; "log_likelihood" fixes both directions the same way, by scaling with how much data
    supports the estimate. Call this twice (positive and negative, to separate output_paths) to
    get both.

    tokens_path/doc_records_path: the same steerling_tokens.pt/steerling_concepts.pt written by
    tokenize_dataset(), reused directly.

    Returns {concept_id: [token_id, ...]}, top_k tokens per concept. Each token must appear at
    least min_support times within that concept's documents (a floor against the cheapest cases
    of spurious noise; "log_likelihood" already discounts small samples on its own, but keeps
    this too, for consistency with "lift").

    Idempotent: if output_path exists, loads and returns it instead of recomputing.
    """
    if metric not in ("lift", "log_likelihood"):
        raise ValueError(
            f"unknown metric {metric!r}, expected 'lift' or 'log_likelihood'"
        )
    if direction not in ("positive", "negative"):
        raise ValueError(
            f"unknown direction {direction!r}, expected 'positive' or 'negative'"
        )
    if p_value is not None and metric != "log_likelihood":
        raise ValueError("p_value requires metric='log_likelihood' (G^2 is what's tested)")
    if specificity_reweight and metric == "lift" and direction == "negative":
        raise ValueError(
            "specificity_reweight needs non-negative scores; metric='lift' negates them for "
            "direction='negative' -- use metric='log_likelihood' instead"
        )

    if output_path and os.path.exists(output_path):
        print(f"Found existing {output_path}, skipping lifted-token computation.")
        with open(output_path, "r", encoding="utf-8") as f:
            return {int(k): v for k, v in json.load(f).items()}

    tokens = torch.load(tokens_path)
    doc_records = torch.load(doc_records_path)

    corpus_counts = Counter()  # token_id -> count across the whole corpus
    concept_counts = (
        {}
    )  # concept_id -> Counter(token_id -> count within that concept's documents)
    total_tokens = len(tokens)

    for doc in doc_records:
        doc_tokens = tokens[
            doc["start"] : doc["end"]
        ].tolist()  # this document's own token ids
        corpus_counts.update(doc_tokens)
        for concept_id in doc["concept_ids"]:
            concept_counts.setdefault(concept_id, Counter()).update(doc_tokens)

    # Pass 1: every candidate (token -> score) that clears the per-concept gates, before any
    # cross-concept comparison or top_k truncation.
    candidates = {}  # concept_id -> {token_id: score}
    for concept_id, counts in concept_counts.items():
        concept_total = sum(counts.values())
        scored = {}
        for token_id, count in counts.items():
            if count < min_support:
                continue
            if word_start_token_ids is not None and token_id not in word_start_token_ids:
                continue
            p_token_given_concept = count / concept_total
            p_token = corpus_counts[token_id] / total_tokens
            lift = p_token_given_concept / p_token
            if direction == "positive" and lift <= 1:
                continue
            if direction == "negative" and lift >= 1:
                continue
            if metric == "lift":
                # descending sort of `score` should surface the strongest association first in
                # both directions: for "positive" that's the highest lift; for "negative" it's
                # the lowest (closest to 0), so negate to keep the same sort direction
                score = lift if direction == "positive" else -lift
            else:
                # magnitude only, no sign -- direction is already enforced by the lift gate above
                score = _log_likelihood_ratio(
                    count, concept_total, corpus_counts[token_id], total_tokens
                )
                if p_value is not None and _chi2_1dof_sf(score) >= p_value:
                    continue
            scored[token_id] = score
        candidates[concept_id] = scored

    # Stage 2: drop tokens shared by too many OTHER concepts (breadth upper tail) -- sees only
    # what Stage 1 (significance) left behind, not the raw vocabulary.
    if specificity_p_value is not None:
        concept_count_per_token = Counter()
        for scored in candidates.values():
            concept_count_per_token.update(scored.keys())
        candidates = _drop_empirical_tail(
            candidates,
            value_of=lambda tid: concept_count_per_token[tid],
            high_p=specificity_p_value,
        )

    # Stage 3: drop tokens that are too rare or too common in the corpus overall -- sees only
    # what Stage 2 left behind. See frequency_tail_p's caveat above before using the low tail.
    if frequency_tail_p is not None:
        candidates = _drop_empirical_tail(
            candidates,
            value_of=lambda tid: corpus_counts[tid],
            low_p=frequency_tail_p,
            high_p=frequency_tail_p,
        )

    # Optional soft re-ranking (see specificity_reweight above) and an optional top_k safety cap
    # -- neither is needed for the sequential hard filters above to have taken effect.
    if specificity_reweight:
        n_concepts = len(candidates)
        concept_count_per_token = Counter()
        for scored in candidates.values():
            concept_count_per_token.update(scored.keys())

    lifted_tokens = {}
    for concept_id, scored in candidates.items():
        if specificity_reweight:
            scored = {
                token_id: score * math.log(n_concepts / concept_count_per_token[token_id])
                for token_id, score in scored.items()
            }
        ranked = sorted(scored.items(), key=lambda kv: kv[1], reverse=True)
        lifted_tokens[concept_id] = [token_id for token_id, _ in ranked[:top_k]]

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(
                {str(k): v for k, v in lifted_tokens.items()}, f, indent=2
            )  # JSON keys must be strings
        print(f"Wrote lifted tokens for {len(lifted_tokens)} concepts to {output_path}")

    return lifted_tokens
