"""Minimal Hydra entry point for building a concept-annotated dataset (the Atlas pipeline).

Self-contained: downloads each configured corpus source, trains its own tokenizer, then runs
the Atlas stages. Supports training on the union of several sources: each is downloaded, tagged,
and assigned independently, but they all share one concept library and one tokenizer, then get
merged into one training set. That shared library is what makes it a real union, not just
concatenated unrelated datasets: every source's chunks are assigned concepts from the same
library.

Which corpus/corpora to build from is a config concern: `corpus.sources` (see
configs/data/corpus/) is a list, one entry per dataset. `atlas.*` (see configs/data/atlas.yaml)
holds the pipeline hyperparameters, shared across every source. Add or remove a dataset from the
union by editing `corpus.sources`, no code changes needed.

Every stage is idempotent: it skips if its own output already exists, so re-running after a
partial failure, or after changing a later stage's hyperparameters, doesn't redo finished work.

Run with defaults:            python build_dataset.py
Override any hyperparameter:  python build_dataset.py atlas.num_documents=2000 atlas.k=80
Build a different corpus:     python build_dataset.py data/corpus=my_corpus
(see README.md for the full explanation of config overrides, unions, and multirun)
"""

import os

import hydra
from omegaconf import DictConfig, OmegaConf
from tokenizers import Tokenizer

from babysteerling.data.babyatlas import (
    assign_concepts,
    build_concept_prototypes,
    build_concepts,
    compute_lifted_tokens,
    embed_concept_labels,
    tag_chunks,
    tokenize_dataset,
)
from babysteerling.data.prepare import download_corpus, train_tokenizer
from babysteerling.data.utils import combine_jsonl


@hydra.main(config_path="configs", config_name="config", version_base=None)
def main(cfg: DictConfig):
    a, c = cfg.atlas, cfg.corpus
    os.makedirs(a.output_dir, exist_ok=True)
    raw_dir = os.path.join(a.output_dir, "raw")

    tokenizer_path = os.path.join(a.output_dir, "tokenizer.json")
    combined_tags_path = os.path.join(a.output_dir, "tags.jsonl")
    concepts_path = os.path.join(a.output_dir, "concepts.json")
    concept_label_embeddings_path = os.path.join(
        a.output_dir, "concept_label_embeddings.npy"
    )
    combined_chunk_concepts_path = os.path.join(a.output_dir, "chunk_concepts.jsonl")
    tokens_path = os.path.join(a.output_dir, "steerling_tokens.pt")
    doc_records_path = os.path.join(a.output_dir, "steerling_concepts.pt")
    lifted_tokens_path = os.path.join(a.output_dir, "lifted_tokens.json")
    lifted_tokens_negative_path = os.path.join(
        a.output_dir, "lifted_tokens_negative.json"
    )
    prototypes_path = os.path.join(a.output_dir, "concept_prototypes.json")

    # download every source first, then train one shared tokenizer up front -- tag_chunks()
    # needs real token boundaries to tag fixed-size blocks instead of whole documents
    input_paths = []
    for source in c.sources:
        input_path = os.path.join(raw_dir, f"{source.name}.txt")
        download_corpus(source.url, input_path)
        input_paths.append(input_path)

    train_tokenizer(
        input_paths,
        tokenizer_path,
        vocab_size=c.tokenizer_vocab_size,
        boundary_token=c.boundary_token,
    )

    tags_paths = []
    for source, input_path in zip(c.sources, input_paths):
        tags_path = os.path.join(a.output_dir, f"tags_{source.name}.jsonl")
        tag_chunks(
            input_path=input_path,
            output_path=tags_path,
            num_documents=a.num_documents,
            document_delimiter=source.document_delimiter,
            prompt_template=a.tag_prompt_template,
            model_name=a.tagging_model,
            batch_size=a.tagging_batch_size,
            max_new_tokens=a.tagging_max_new_tokens,
            seed=a.seed,
            block_len=a.block_len,
            tokenizer_path=tokenizer_path,
        )
        tags_paths.append(tags_path)

    # one shared concept library, built from every source's tags combined: this is what makes
    # it a real union, not just concatenated datasets
    combine_jsonl(tags_paths, combined_tags_path)
    build_concepts(
        tags_path=combined_tags_path,
        output_path=concepts_path,
        embed_model_name=a.embed_model,
        label_model_name=a.tagging_model,
        k=a.k,
        target_tags_per_cluster=a.target_tags_per_cluster,
        min_cluster_size=a.min_cluster_size,
        tags_per_label_prompt=a.tags_per_label_prompt,
        dedup_threshold=a.dedup_threshold,
        batch_size=a.label_batch_size,
        max_new_tokens=a.label_max_new_tokens,
        seed=a.seed,
        label_prompt_template=a.label_prompt_template,
        coherence_threshold=a.coherence_threshold,
    )
    embed_concept_labels(
        concepts_path=concepts_path,
        output_path=concept_label_embeddings_path,
        embed_model_name=a.embed_model,
    )

    # optional (off by default, extra LLM cost): synthetic positive/negative/unrelated
    # prototypes per concept. Only needs concepts.json, so it can run here instead of waiting
    # on assignment/tokenization
    if a.enable_prototypes:
        build_concept_prototypes(
            concepts_path=concepts_path,
            output_path=prototypes_path,
            n_proto=a.n_proto,
            embed_model_name=a.embed_model,
            generation_model_name=a.tagging_model,
            batch_size=a.prototype_batch_size,
            max_new_tokens=a.prototype_max_new_tokens,
            prompt_templates=OmegaConf.to_container(a.prototype_prompt_templates),
        )

    # per source: assign against the shared library, then merge into one training set
    chunk_concepts_paths = []
    for source, tags_path, input_path in zip(c.sources, tags_paths, input_paths):
        chunk_concepts_path = os.path.join(
            a.output_dir, f"chunk_concepts_{source.name}.jsonl"
        )
        assign_concepts(
            tags_path=tags_path,
            concepts_path=concepts_path,
            output_path=chunk_concepts_path,
            input_path=input_path,
            document_delimiter=source.document_delimiter,
            enable_scale_up=a.enable_scale_up,
            num_scaleup_documents=a.num_scaleup_documents,
            similarity_floor=a.similarity_floor,
            embed_model_name=a.embed_model,
        )
        chunk_concepts_paths.append(chunk_concepts_path)

    combine_jsonl(chunk_concepts_paths, combined_chunk_concepts_path)
    tokenize_dataset(
        chunk_concepts_path=combined_chunk_concepts_path,
        tokenizer_path=tokenizer_path,
        tokens_output_path=tokens_path,
        concepts_output_path=doc_records_path,
        boundary_token=c.boundary_token,
        block_len=a.block_len,
    )

    # per-concept lifted tokens (Section 4.4): the token-level attribution babysteerling.steering
    # needs for steering-training and its ability metrics. Positive (over-represented) and
    # negative (under-represented) associations are saved to separate files -- steering only
    # consumes the positive one today, the negative file is for inspection/analysis.
    word_start_token_ids = None
    if a.lifted_word_start_only:
        vocab = Tokenizer.from_file(tokenizer_path).get_vocab()
        word_start_token_ids = {
            tid for piece, tid in vocab.items() if piece.startswith("Ġ")
        }
    compute_lifted_tokens(
        tokens_path=tokens_path,
        doc_records_path=doc_records_path,
        output_path=lifted_tokens_path,
        top_k=a.lifted_top_k,
        min_support=a.lifted_min_support,
        metric=a.lifted_metric,
        direction="positive",
        p_value=a.lifted_p_value,
        word_start_token_ids=word_start_token_ids,
        specificity_reweight=a.lifted_specificity_reweight,
    )
    compute_lifted_tokens(
        tokens_path=tokens_path,
        doc_records_path=doc_records_path,
        output_path=lifted_tokens_negative_path,
        top_k=a.lifted_top_k,
        min_support=a.lifted_min_support,
        metric=a.lifted_metric,
        direction="negative",
        p_value=a.lifted_p_value,
        word_start_token_ids=word_start_token_ids,
        specificity_reweight=a.lifted_specificity_reweight,
    )

    source_names = ", ".join(s.name for s in c.sources)
    print(
        f"\nDataset build complete in {a.output_dir!r} from source(s): {source_names}. "
        f"Train on it with: python train.py data.data_dir={a.output_dir}"
    )


if __name__ == "__main__":
    main()
