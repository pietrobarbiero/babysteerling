"""Regenerates concept_topk_heatmap.json for existing checkpoints, by hash, without going
through run_auto.py's hash/training machinery -- loads each checkpoint directly from its own
saved config.yaml, so there is no risk of a hash mismatch silently kicking off a fresh retrain.

Usage: python backfill_heatmaps.py <hash> [<hash> ...]
"""
import json
import os
import sys

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch_concepts.nn import DeterministicInference

from babysteerling import diffusion
from babysteerling.data.utils import load_tokenizer
from babysteerling.loader import ConceptDataModule
from babysteerling.loss import Weighted
from babysteerling.trainer import LightningLM

CHECKPOINTS_DIR = "checkpoints/babysteerling-runs"


def build_loss_kwargs(loss_cfg) -> dict:
    kwargs = {}
    for name, (module_cfg, weight) in loss_cfg.get("losses", {}).items():
        kwargs[f"{name}_loss"] = Weighted(instantiate(module_cfg), weight)
    for name, metric_cfg in loss_cfg.get("metrics", {}).items():
        kwargs[f"{name}_metric"] = instantiate(metric_cfg)
    return kwargs


def backfill(config_hash: str) -> None:
    run_ckpt_dir = os.path.join(CHECKPOINTS_DIR, config_hash)
    ckpt_path = os.path.join(run_ckpt_dir, "last.ckpt")
    cfg = OmegaConf.load(os.path.join(run_ckpt_dir, "config.yaml"))

    tok, vocab_size, decode = load_tokenizer(cfg.data.data_dir)
    dm = ConceptDataModule(
        data_dir=cfg.data.data_dir,
        block_size=cfg.data.block_size,
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        min_lifted_tokens=cfg.data.min_lifted_tokens,
        pin_memory=cfg.data.pin_memory,
        train_val_split=cfg.data.train_val_split,
        vocab_size=vocab_size,
    )
    dm.setup("fit")

    mask_token_id = diffusion.ensure_mask_token(tok)
    model_kwargs = {
        "vocab_size": len(tok.get_vocab()),
        "block_size": cfg.data.block_size,
        "inference": DeterministicInference,
        "out_concepts": [c["label"] for c in dm.concepts],
        "mask_token_id": mask_token_id,
        "steering_every_n_steps": cfg.steering.every_n_steps,
        "inj_layer": cfg.steering.inj_layer,
        "tau": cfg.steering.tau,
        "concept_label_embeddings": dm.concept_label_embeddings,
        "group_similarity_threshold": cfg.intervention_eval.group_similarity_threshold,
        "group_max_cluster_size": cfg.intervention_eval.group_max_cluster_size,
    }
    loss_kwargs = build_loss_kwargs(cfg.loss) if "loss" in cfg else {}
    model = instantiate(
        cfg.model,
        **cfg.backbone,
        **cfg.bottleneck,
        **loss_kwargs,
        **model_kwargs,
        _recursive_=False,
    )
    pl_model = LightningLM.load_from_checkpoint(ckpt_path, model=model)

    pl_model.model.eval()
    with torch.no_grad():
        diagnostics = pl_model.model.diagnostics(decode)
    heatmap_fig = diagnostics.get("concept_topk_heatmap")
    if heatmap_fig is None:
        print(f"{config_hash}: no concept_topk_heatmap in diagnostics(), skipping")
        return

    trace = heatmap_fig.data[0]
    heatmap_path = os.path.join(run_ckpt_dir, "concept_topk_heatmap.json")
    with open(heatmap_path, "w") as f:
        json.dump(
            {
                "concepts": [str(c) for c in trace.y],
                "columns": [str(c) for c in trace.x],
                "weights": [[float(w) for w in row] for row in trace.z],
                "tokens": [[str(t) for t in row] for row in trace.text],
            },
            f,
        )
    print(f"{config_hash}: wrote {heatmap_path}")


if __name__ == "__main__":
    for h in sys.argv[1:]:
        backfill(h)
