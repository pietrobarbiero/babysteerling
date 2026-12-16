# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Core engineering rules (read first)
These are universal rules, not specific to this codebase. They take priority over convenience or speed. If a task genuinely seems to require breaking one of these, stop and ask the user first rather than silently overriding it.

Read before you write. Read the files you're about to touch before editing. Copy patterns that already exist; check what the project actually imports/depends on. If you can't find a pattern to follow, ask instead of guessing.
Think before you code. State the assumption you're making when a request is ambiguous (e.g. "add authentication" is several different things — name the one you picked) and name the tradeoff. If something is genuinely confusing, stop and ask rather than filling the gap with plausible-looking code — that's the code that passes review and fails in production.
Simplicity. Write the minimum code that solves the problem in front of you, not the minimum that could solve every future version of it. Resist premature abstraction, skip error handling for errors that cannot occur, hardcode values until there's a real reason to configure them. If the only reason something is abstracted is "in case we need to," it's over-built.
Surgical changes. Keep the diff as small as the task allows. Don't touch what you weren't asked to touch, match existing style, don't reformat. Every changed line should be justifiable by the task — if a line is there because "while I was in there," revert it.
Verification. The gap between code that works and code you think works is testing. When fixing a bug, reproduce the failure first, watch it fail, then fix it — that's the only proof you fixed the cause and not the symptom. Test behavior that can actually break, not incidental structure (e.g. not "a constructor sets a field").
Goal-driven execution. Every task needs a success criterion before code is written ("add validation" becomes "reject a missing/malformed email with 400 and a clear message, and test both cases"). For anything multi-step, state the plan first so it can be corrected before a lot of work goes in.
Debugging. When something breaks, investigate — don't guess. Read the whole error and stack trace, reproduce the problem before changing anything, change one thing at a time. Find out why something is null instead of adding a null check that just moves the bug somewhere quieter.
Dependencies. Every dependency is permanent code you don't control. Before adding one, check whether the project or the standard library already does it. If you do add one, say why, so the choice is visible rather than smuggled into the manifest.
Communication. Say what you did and why, not just a block of code. Flag concerns even when you did exactly what was asked. Be precise about uncertainty: "I'm not sure this library supports streaming" tells the user what to verify; "I think this should work" doesn't.
Common failure modes to catch yourself in — stop, don't push through: the Kitchen Sink (restructuring unrelated code while you're in there), the Wrong Abstraction (abstracting before you've seen the pattern repeat), the Optimistic Path (happy path handled, errors ignored), the Runaway Refactor (a fix that cascades across files it didn't need to touch).

To run stuff use env: 
/Users/pie/.local/share/mamba/envs/babysteerling

## What this is

A didactic, from-scratch, laptop-trainable implementation of Guide Labs' Steerling architecture
(a concept-bottleneck language model) and their Atlas pipeline for building the concept dataset it
trains on (see `NOTICE` for attribution — this is an independent implementation, not a fork).

The repo has two parallel tracks that must stay independent of each other:

- **`0_gpt_chars/`, `1_gpt_tokens/`, `2_atlas/`, `3_steerling/`**: numbered, single-file scripts
  meant to be read top to bottom, one build step at a time (bigram → GPT → tokenizer → Atlas
  concept pipeline → Steerling bottleneck). They are intentionally self-contained: **never** make
  them import from `babysteerling`, and never make `babysteerling`/`experiments` depend on them.
  Refactoring them to reduce duplication defeats their purpose.
- **`babysteerling/` + `experiments/`**: the same architecture and pipeline as a real installable
  package, driven by Hydra configs instead of hardcoded constants, with W&B logging. This is where
  actual feature work happens.

## Setup and common commands

```bash
pip install -e ".[atlas]"        # editable install; `atlas` extra pulls in dataset-building deps
                                  # (transformers, sentence-transformers, scikit-learn, accelerate)
wandb login                      # one-time, or use wandb.mode=offline/disabled below
```

Build a dataset (first time only — downloads TinyStories, trains a tokenizer, runs the 4 Atlas
stages tag/cluster/assign/tokenize; every stage is idempotent and skips if its output already
exists):
```bash
cd experiments
python build_dataset.py
```

Train:
```bash
python train.py
```

Override any hyperparameter from the CLI, no file editing:
```bash
python train.py training.lr=1e-3 training.max_steps=2000
python train.py model=deep_head                     # swap a whole config variant
python train.py model=diffusion                     # masked-diffusion backbone instead of causal
```

Parallel sweeps (Hydra multirun, needs the joblib launcher):
```bash
python train.py -m model=base,deep_head training.lr=1e-3,3e-4 hydra/launcher=joblib hydra.launcher.n_jobs=4
```

Crash-resilient training (retries on the known MPS SIGTRAP, e.g. pytorch/pytorch#178079; relies
on `train.py`'s own resumable checkpoint keyed by a config hash, so re-running the exact same args
picks up where it left off instead of restarting):
```bash
./train_resilient.sh -m model=linear_selector wandb.group=test_proto
```

Run without a W&B account: `python train.py wandb.mode=offline` or `wandb.mode=disabled`.

**There is no test suite or CI.** The project's own bar (see `CONTRIBUTING.md`) is: sanity-check
a change by running `experiments/train.py` end to end with `training.max_steps` overridden to a
small number.

## Architecture

### The concept bottleneck (`babysteerling/model.py`, `babysteerling/nn/bottleneck.py`)

The core idea: instead of letting the model use its hidden state `h` however it wants, split it
into three parts that sum back to it, right before the final vocab projection:

```
h_bar = k_hat (known concepts) + u_hat (unknown concepts) + epsilon (residual)
```

- `k_hat`: passed through a small set of human/LLM-labeled "known" concepts (from the Atlas
  pipeline).
- `u_hat`: passed through a larger set of concepts the model discovers on its own
  (`unknown_ratio * n_known`).
- `epsilon`: whatever's left (`h - k_hat - u_hat`), dropout-regularized so the model can't just
  dump everything there to avoid using a concept.

Because the head is linear by default, every output logit decomposes exactly into a
known/unknown/residual contribution — that's what makes predictions traceable back to concepts
(see `training.concept_contribution`).

`SteerlingGPT` (`model.py`) composes backbone + bottleneck + head as one `nn.Module`.
`SteerlingDiffusion` subclasses it, swapping only `generate()` and the attention mask for a
masked-diffusion objective (block-causal: bidirectional within a block of `diff_block_len`
tokens, causal across blocks — see `babysteerling/diffusion.py`). Everything else (forward,
losses, training loop) is shared; `model.backbone_type` / `cfg.model.backbone_type` is the only
switch, threaded through `experiments/train.py`'s `train_step`/`eval_losses` closures.

### Known-concept encoders (`babysteerling/nn/bottleneck.py`, `babysteerling/nn/prototype.py`)

`known_encoder_type` picks how `k_hat` is computed; all four variants share the same
`activation()`/`embed()`/`forward()` interface so nothing downstream (loss, steering, training)
needs to know which is active:

- `"dense"` (default): a small MLP/sparse-embedding over the known concept library.
- `"linear_selector"` / `"product_key"`: pick a subset of candidate concepts per token (the
  *selector*), then score them against prototype content (the *predictor*) — selector and
  predictor are orthogonal, mix-and-match.
- `"prototype_attention"`: scores *all* concepts against their prototypes, chunked +
  gradient-checkpointed to bound memory.

The last three need `proto_token_ids`, built by `data/utils.py`'s
`load_concept_prototype_tokens` (LLM-generated prototype sentences from
`concept_prototypes.json`) or, when `predictor_type="lifted_tokens"`,
`load_lifted_token_prototypes` (each concept's own most over/under-represented real corpus
tokens, from `lifted_tokens.json` — the Atlas pipeline's "lift metric").

### Losses (`babysteerling/loss.py`)

Four terms, combined in `compute_losses`: LM cross-entropy, `ConceptLoss` (BCE on
doc-level soft-OR aggregated concept predictions — a concept label means "appears somewhere in
this doc", not "at every token"), `ReconstructionLoss` (does `u_hat` capture what `k_hat`
misses?), `IndependenceLoss` (decorrelates `k_hat`/`u_hat` so the unknown head doesn't just
re-learn the known one; only the unknown side gets gradient). All are pure functions over
logits/intermediates already produced by a forward pass — nothing in `loss.py` runs the model.

### The Atlas dataset pipeline (`babysteerling/data/babyatlas/`, driven by `experiments/build_dataset.py`)

Four idempotent stages, run per corpus source then merged: `tag_chunks` (LLM tags raw text
chunks) → `build_concepts` (embed + cluster tags into a canonical concept library, optionally
`build_concept_prototypes` for synthetic pro/con/unrelated sentences per concept) →
`assign_concepts` (assign library concepts back to each source's chunks) → `tokenize_dataset`
(BPE-tokenize into the final `steerling_tokens.pt` / `steerling_concepts.pt`). A final
`compute_lifted_tokens` pass computes per-concept over/under-represented tokens for steering.

**Corpus vs. processing are separate configs**: `configs/corpus/*.yaml` says *what* data
(`sources: [{name, url, document_delimiter}]`, `tokenizer_vocab_size`, `boundary_token`);
`configs/atlas/*.yaml` says *how* to process it (sample size, models, clustering thresholds,
tag/label prompt templates). Training on several corpora at once = more entries in `sources`; they
all get tagged independently but share one concept library and one tokenizer, which is what makes
it a real union rather than concatenated datasets.

### Data loading (`babysteerling/data/utils.py`)

Plain functions, not a `torch.Dataset`: a batch is random token windows (`get_batch`, standard
nanoGPT-style sampling) plus a lookup of which documents overlap each window
(`overlapping_docs`/`build_supervision`, binary search via sorted `doc_starts`) — that lookup
doesn't fit a map-style Dataset well. `filter_concepts_by_lifted_tokens` drops concepts with too
little token-level signal and **renumbers survivors contiguously** (concept ids are positional
indices into the model's embedding tables everywhere downstream) — call it right after
`load_dataset()`, every time, in-memory only; it never touches files on disk.

### Steering (`babysteerling/steering.py`)

Opt-in (`cfg.steering.enabled`, imported lazily so a default run never pays for it). Two
mechanisms: pure inference-time steering (`steered`/`injected_at` context managers add a
concept's learned embedding direction into hidden states at a chosen layer, `calibrate_gamma`
scales the strength so it's comparable across concepts) and steering-*training*
(`run_steering_batch`, an alternate training step with `respond_loss`/`express_loss` in place of
the concept/reconstruction/independence losses, using the same lifted-token attribution the Atlas
pipeline already computes rather than a new LLM-tagging stage). Built on `pytorch_concepts`'
Strategy/Policy abstractions; `InterventionModule` flattens `[B,T,F]` to `[B*T,F]` before calling
into it since that library only supports 2-D `[B,F]`.

### `experiments/` is a thin adapter, not where logic lives

`train.py` and `build_dataset.py` only unpack a Hydra `cfg` and call into the installed
`babysteerling` package — they own no reusable logic themselves. If you're adding a feature, it
almost always belongs in the package, not here. See `experiments/README.md` for the full
config-override/sweep/comparison workflow (it's kept up to date and detailed — read it before
touching Hydra configs).

## Conventions

- Flat, explicit code with inline shape comments on tensor ops (e.g. `# shape: [B, T, d]`) —
  follow this style in any file under `babysteerling/`.
- No abstraction beyond what a change actually needs; don't introduce config objects, plugin
  systems, etc. for a one-off variant — copy the pattern in
  `experiments/configs/model/deep_head.yaml` (a `defaults: [base, _self_]` override file) instead.
- Every dataset-build/pipeline stage should be idempotent (skip if its output file already
  exists) — new pipeline stages should follow this.
