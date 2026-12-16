import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from omegaconf import OmegaConf

CHECKPOINTS_DIR = "checkpoints/babysteerling-runs"
OUTPUT_DIR = "reports/plots"

# Chart chrome, matching the house style (see dataviz skill: references/palette.md). SURFACE is
# pure white, not the usual slightly-off-white default -- a paper figure sitting on a white page
# shows any off-white tint as a visible gray box.
SURFACE = "#ffffff"
PRIMARY_INK = "#0b0b0b"
SECONDARY_INK = "#52514e"
MUTED_INK = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"

# Validated categorical palette, fixed order -> every model gets a stable color across all
# plots regardless of which subset FILTERS includes. Order follows MODEL_LABELS declaration
# order; models without a MODEL_LABELS entry get the remaining slots, alphabetically.
CATEGORICAL_PALETTE = [
    "#2a78d6",  # blue
    "#eb6834",  # orange
    "#1baf7a",  # aqua
    "#eda100",  # yellow
    "#e87ba4",  # magenta
    "#008300",  # green
    "#4a3aa7",  # violet
    "#e34948",  # red
]

sns.set_theme(
    style="ticks",
    rc={
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": BASELINE,
        "axes.labelcolor": MUTED_INK,
        "text.color": PRIMARY_INK,
        "xtick.color": MUTED_INK,
        "ytick.color": MUTED_INK,
        "grid.color": GRIDLINE,
        "font.family": "serif",
        "text.usetex": True,
        "font.size": 18,
        "axes.labelsize": 20,
        "axes.titlesize": 20,
        "xtick.labelsize": 18,
        "ytick.labelsize": 18,
        "legend.fontsize": 17,
    },
)

# Dotted path into each run's config.yaml -> allowed value(s). A run is included only if it
# matches every filter below. Leave empty to plot every run found under CHECKPOINTS_DIR.
FILTERS = {
    "model.wandb_name": {
        "alm-cb",
        "alm-naive_residual",
        "alm-steerling",
        "alm-sae",
        "alm-concept_steering_v6",
    },
}

# Config hashes to drop even if they match FILTERS. alm-residual (ICRM_old) picked up several
# loss/metric terms over time (express_on_concept/_pred, lifted_mass_effect_*) -- these hashes
# predate that and would otherwise get merged in as bogus "seed replicates" of the current
# (957515f599d13367 seed=1337, 02b098aa4a6df3f1 seed=1338) config: 27056b33cf7ec40a/
# ddeed508a090efbc (original 7-loss-term config, seed=1337), d6df0e62b3ca61b3 (9-loss-term
# express_on_concept retrain, seed=1337), ba054571009a9a5b (9-loss-term, seed=1338),
# 157e44b4ac7f8c31 (9-loss-term, seed=1339).
EXCLUDE_HASHES = {
    "27056b33cf7ec40a",
    "ddeed508a090efbc",
    "d6df0e62b3ca61b3",
    "ba054571009a9a5b",
    "157e44b4ac7f8c31",
}

# Raw model.wandb_name -> display name used for bar labels. Unmapped names are shown as-is.
MODEL_LABELS = {
    "alm-none": "LM",
    "alm-cb": "CBM",
    "alm-naive_residual": "CRM",
    "alm-steerling": "Steerling",
    "alm-residual": "ICRM_old",
    "alm-sae": "LM+SAE",
    "alm-residual_sum": "ICRM-sum",
    "alm-residual_sum_isolated": "ICRM-sum-iso",
    "alm-concept_steering": "CSM",
    "alm-concept_steering_joint": "CSM-joint",
    "alm-concept_steering_v2": "CSM-v2",
    "alm-concept_steering_v3": "CSM-v3",
    "alm-concept_steering_v4": "CSM-v4",
    "alm-concept_steering_v5": "CSM-v5",
    "alm-concept_steering_v6": "ICRM",
}

# Config hash -> display name, for runs that share a wandb_name with a different config.
HASH_LABELS = {}

# Raw metrics.csv metric -> display name used for plot titles. Unmapped metrics are shown as-is.
# The "(concept-only)" entries are always the hatched bar in their METRIC_GROUPS pair (see below):
# both are computed from a next_token(_residual) query given `concepts` evidence only, no
# `latent` -- the plain-named entries fold `latent` in too (see bottleneck/residual.py step()).
METRIC_LABELS = {
    "val/concept_macro_roc_auc": "Macro ROC-AUC",
    "val/token": "LM Accuracy (concept-only)",
    "val/concept_macro_pr_auc": "Macro PR-AUC",
    "val/causal_concept_effect": "Causal Concept Effect",
    "val/total_loss": "Total Loss",
    "val/token_loss": "Token Loss (concept-only)",
    "val/concept_loss": "Concept Loss",
    "val/reconstruction_loss": "Reconstruction Loss",
    "val/independence_loss": "Independence Loss",
    "val/token_residual": "LM Accuracy",
    "val/causal_concept_effect_concept": "Causal Concept Effect (concept-only)",
    "val/token_residual_loss": "Token Loss",
    "val/perplexity": "Perplexity (concept-only)",
    "val/perplexity_residual": "Perplexity",
}

# Metric pairs rendered as ONE grouped barplot instead of two separate ones: each model gets two
# bars side by side (same color, one bar hatched) tucked close together, with a bigger gap
# between different models' pairs. Each tuple is (base_metric, variant_metric, hatch_base) --
# base_metric/variant_metric are raw metrics.csv names; base_metric must be the one every model
# in the group logs (it's what solo models, missing variant_metric entirely, render with) --
# variant_metric is the extra one only paired (e.g. residual-bottleneck) models additionally log.
# hatch_base picks which of the two paired bars gets the hatch, independent of that data-presence
# role: False hatches variant_metric (the default), True hatches base_metric instead.
METRIC_GROUPS = [
    ("val/token", "val/token_residual", True),
    ("val/causal_concept_effect", "val/causal_concept_effect_concept", False),
    ("val/token_loss", "val/token_residual_loss", True),
    ("val/perplexity", "val/perplexity_residual", True),
]

# Models whose intervention bars (in the causal-effect and group-intervention plots) are hatched
# to flag they're computed by a different mechanism than every other model's bar: Steerling's
# exact reconstruction identity makes query_next_token's concept-evidence override an
# architectural no-op (it cancels any "concepts" override regardless of value), so
# SteerlingMixin.step()/run_group_intervention_eval compute it via embedding-direction injection
# instead (see steering.injected_at/steered) -- same metric/variant slot, different computation.
INJECTED_MODELS = {"Steerling", "ICRM"}

# Models whose SOLO bar (only the base metric, no variant_metric pairing -- see
# plot_combined_metric_group) is hatched per INJECTED_MODELS above. INJECTED_HATCH instead of
# VARIANT_HATCH, since VARIANT_HATCH already means something else in this plot: the
# concept-only-ablation-head pairing CRM/ICRM use. Keyed by base_metric.
SOLO_HATCH_MODELS = {
    "val/causal_concept_effect": INJECTED_MODELS,
}
GROUPED_METRICS = {metric for pair in METRIC_GROUPS for metric in pair[:2]}

# Metrics plotted on a log y-axis instead of linear -- for metrics that span orders of magnitude
# (e.g. perplexity), a linear axis squashes every low-value model into a sliver near zero.
LOG_SCALE_METRICS = {"val/perplexity", "val/perplexity_residual"}

# Bar geometry, shared by every plot. BAR_WIDTH is the rendered width of EVERY single bar --
# solo or inside a pair -- so bars are always the same thickness no matter which chart they're
# in. PAIR_GAP is seaborn's own `gap` fraction between the two dodged bars inside one pair; to
# keep each of those bars at BAR_WIDTH despite the gap eating into them, the dodge call is given
# width=BAR_WIDTH * 2 / (1 - PAIR_GAP) (seaborn splits that across 2 hues, then shrinks by gap).
# Model ticks are 1 apart, so a pair's total footprint (2 * BAR_WIDTH + gap) must stay under 1 to
# avoid crowding neighboring models -- if you widen either constant, check for that.
BAR_WIDTH = 0.28
PAIR_GAP = 0.25

# Standard-deviation multiplier used by every error bar in this file (seaborn's errorbar="sd"
# plots, aggregate_across_seeds, and plot_tradeoff) -- a plain spread, not a CI (with as few as
# 2-3 seeds, a CI claim is less honest than a plain spread), just scaled up from the raw +/-1
# std for visibility, since several models' seed-to-seed spread is small enough to vanish at 1x.
STD_MULTIPLIER = 2

# Passed to every sns.barplot() that plots RAW per-seed scalars directly (build_dataframe's
# metrics.csv values -- unlike the per-sample-CSV plots, which pre-aggregate across seeds
# themselves via aggregate_across_seeds and draw their error bar manually). errorbar=("sd", N)
# makes seaborn's own built-in aggregation (mean, since multiple seed-replicate rows now share
# one "run" label -- see label_run) report +/- STD_MULTIPLIER sample std instead of its
# bootstrap-CI default. Degenerates to a zero-length error bar with exactly 1 seed, same as every
# plot's appearance before multi-seed data existed.
SEED_ERRORBAR_KWS = dict(
    errorbar=("sd", STD_MULTIPLIER),
    capsize=0.15,
    err_kws={"color": PRIMARY_INK, "linewidth": 1.2},
)

# Bottom margin reserved by every figure's tight_layout(rect=...), legend or not -- so the
# plotted axes region sits at the identical fractional height in every PNG regardless of which
# this one has. Papers place these plots side by side at a shared \linewidth fraction; a
# per-plot rect (e.g. a smaller one on figures without a legend) throws that off, since the
# axes box then starts/ends at a different fraction of the image in each file. Sized for a
# 2-row legend (LEGEND_NCOL wraps a 3-entry legend to 2 rows, ~0.76in tall at height=5.5 --
# measured via a scratch fig.legend() render) plus a little breathing room.
LEGEND_MARGIN = 0.16
VARIANT_HATCH = "//"
# Distinct from VARIANT_HATCH -- marks INJECTED_MODELS' bars (a different intervention
# mechanism, not the concept-only/full-prediction pairing VARIANT_HATCH already means).
INJECTED_HATCH = "xx"
# Caps every fig.legend() at 2 columns -- a 3-entry legend in 1 row forced the canvas wide
# enough to leave visible dead space between bars and shrink everything else (bars, fonts)
# relative to it; wrapping to 2 rows instead keeps the figure no wider than a 2-entry legend
# needs (see figsize()'s floor).
LEGEND_NCOL = 2
BAR_LABEL_FONTSIZE = 15
# Metrics whose bars keep a numeric value label on top -- every other plot dropped these for
# visual clarity, but the ROC/PR-AUC bars sit close enough to each other (and to the 0.5/1.0
# reference range readers already have in mind) that the exact value is worth keeping legible,
# and perplexity spans a wide enough range across models that the log-scale axis alone makes
# precise comparison hard to read off. Checked against base_metric in plot_combined_metric_group
# (METRIC_GROUPS pairs), and against metric directly in the generic per-metric loop.
BAR_LABEL_METRICS = {
    "val/concept_macro_roc_auc",
    "val/concept_macro_pr_auc",
    "val/perplexity",
}


_LATEX_SPECIALS = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def savefig(fig, path_without_ext: str, **kwargs) -> None:
    """Saves fig as both PNG (quick viewing) and PDF (paper figures) at the same path/kwargs."""
    fig.savefig(f"{path_without_ext}.png", **kwargs)
    fig.savefig(f"{path_without_ext}.pdf", **kwargs)


def figsize(n_categories: int, height: float) -> tuple:
    """Figure width scales with the number of x-axis categories instead of a fixed constant --
    a fixed canvas leaves a growing band of empty space on the sides as FILTERS narrows which
    runs get plotted (e.g. dropping every DLM run), and bars/fonts end up tiny relative to all
    that blank margin. 1.5in/category keeps bars and their value labels comfortably large.

    The 8.6 floor isn't about bars -- it's wide enough to fit the longest fig.legend() row in
    this file at LEGEND_NCOL=2 (the causal-effect combined plot's 3-entry legend, wrapped to 2
    rows of up to 2 entries each, at legend.fontsize -- measured via a scratch fig.legend()
    render at ~8.52in) without clipping. A single-row (ncol=3) legend measured ~11.8in, which
    forced the whole canvas that much wider and left bars/fonts looking tiny relative to all the
    resulting dead space -- LEGEND_NCOL keeps the legend (and so the canvas) no wider than it'd
    be with 2 entries. savefig() deliberately doesn't use bbox_inches="tight" (content-dependent
    per-figure cropping breaks side-by-side alignment in a paper, since two plots with the same
    category count would no longer end up pixel-identical in size) -- so unlike a "tight" save,
    anything that doesn't fit here is silently cut off at the canvas edge instead of
    auto-expanding the saved image to fit it.
    """
    return (max(8.6, 1.5 * n_categories + 1.3), height)


def latex_escape(text: str) -> str:
    """Escapes TeX special characters in labels that may come from raw config/metric names
    (MODEL_LABELS/METRIC_LABELS are opt-in, so unmapped names fall back to e.g. "val/token_loss"
    or "alm_residual", which would otherwise break usetex rendering). Also falls back non-ASCII
    characters (e.g. the U+FFFD replacement character a small/undertrained model's decoded BPE
    tokens can contain) and non-printable ASCII control characters (e.g. BEL/\\x07, which raw
    BPE-decoded tokens can also contain) to "?" -- usetex chokes on both.
    """
    text = "".join(ch if ch.isascii() and ch.isprintable() else "?" for ch in text)
    return "".join(_LATEX_SPECIALS.get(ch, ch) for ch in text)


def discover_runs(checkpoints_dir: str) -> list[dict]:
    """Finds every checkpoint dir that has both metrics.csv and config.yaml.
    intervention_perplexity.csv and intervention_lifted_freq.csv (both from run_auto.py's
    intervention eval) are optional -- None for runs that don't have them
    (bottleneck=none -- nothing to intervene on there)."""
    runs = []
    pattern = os.path.join(checkpoints_dir, "*", "metrics.csv")
    for metrics_path in sorted(glob.glob(pattern)):
        run_dir = os.path.dirname(metrics_path)
        config_path = os.path.join(run_dir, "config.yaml")
        if not os.path.exists(config_path):
            continue
        intervention_ppl_path = os.path.join(run_dir, "intervention_perplexity.csv")
        intervention_lifted_freq_path = os.path.join(
            run_dir, "intervention_lifted_freq.csv"
        )
        group_intervention_path = os.path.join(
            run_dir, "group_intervention_lifted_freq.csv"
        )
        group_intervention_ppl_path = os.path.join(
            run_dir, "group_intervention_perplexity.csv"
        )
        runs.append(
            {
                "config_hash": os.path.basename(run_dir),
                "cfg": OmegaConf.load(config_path),
                "metrics": pd.read_csv(metrics_path),
                "intervention_perplexity": (
                    pd.read_csv(intervention_ppl_path)
                    if os.path.exists(intervention_ppl_path)
                    else None
                ),
                "intervention_lifted_freq": (
                    pd.read_csv(intervention_lifted_freq_path)
                    if os.path.exists(intervention_lifted_freq_path)
                    else None
                ),
                "group_intervention_lifted_freq": (
                    pd.read_csv(group_intervention_path)
                    if os.path.exists(group_intervention_path)
                    else None
                ),
                "group_intervention_perplexity": (
                    pd.read_csv(group_intervention_ppl_path)
                    if os.path.exists(group_intervention_ppl_path)
                    else None
                ),
            }
        )
    return runs


def matches_filters(cfg, filters: dict) -> bool:
    for key, allowed in filters.items():
        allowed = {allowed} if isinstance(allowed, str) else set(allowed)
        if OmegaConf.select(cfg, key) not in allowed:
            return False
    return True


def label_run(cfg, config_hash: str) -> str:
    """Human-readable bar label. Runs that share a wandb_name are DELIBERATELY merged under the
    same label -- they're seed replicates of the same model config (model.wandb_name doesn't
    encode seed), and every downstream plot aggregates same-label hashes into one bar with an
    error bar across them (see aggregate_across_seeds / the errorbar="sd" sns.barplot calls)
    instead of rendering one bar per hash. A genuinely unrelated run that happens to collide on
    wandb_name would silently merge too -- use EXCLUDE_HASHES to drop a stale/unwanted hash
    rather than relying on hash-suffix disambiguation, which this used to do and no longer does.
    """
    if config_hash in HASH_LABELS:
        return HASH_LABELS[config_hash]
    label = OmegaConf.select(cfg, "model.wandb_name") or config_hash
    return MODEL_LABELS.get(label, label)


def compute_run_labels(runs: list[dict]) -> dict[str, str]:
    """config_hash -> display label, computed once so every plot (metrics, intervention eval)
    aggregates and colors the same model identically."""
    return {run["config_hash"]: label_run(run["cfg"], run["config_hash"]) for run in runs}


def build_dataframe(runs: list[dict], run_labels: dict[str, str]) -> pd.DataFrame:
    rows = []
    for run in runs:
        label = run_labels[run["config_hash"]]
        for _, row in run["metrics"].iterrows():
            rows.append({"run": label, "metric": row["metric"], "value": row["value"]})
    return pd.DataFrame(rows)


def build_intervention_sample_df(
    runs: list[dict], run_labels: dict[str, str]
) -> pd.DataFrame:
    """Per-sample rows (no aggregation): one row per (run, sample_idx, variant) with that
    sample's perplexity and lifted-token probability mass, for every run that has both
    intervention_perplexity.csv and intervention_lifted_freq.csv.

    Kept as raw per-sample rows (rather than pre-aggregated) so aggregate_across_seeds can do
    its own two-level aggregation downstream: per (run, config_hash, variant) first, then mean
    +/- std across the config_hash's sharing a run (seed replicates) -- config_hash is carried
    through here so that second level has something to group by.
    """
    frames = []
    for run in runs:
        ppl, freq = run["intervention_perplexity"], run["intervention_lifted_freq"]
        if ppl is None or freq is None or ppl.empty or freq.empty:
            continue
        merged = pd.merge(ppl, freq, on=["sample_idx", "variant"])
        if merged.empty:
            continue
        frames.append(
            merged.assign(run=run_labels[run["config_hash"]], config_hash=run["config_hash"])
        )
    if not frames:
        return pd.DataFrame(
            columns=["run", "config_hash", "sample_idx", "variant", "perplexity", "lifted_freq"]
        )
    return pd.concat(frames, ignore_index=True)


def build_group_intervention_df(
    runs: list[dict], run_labels: dict[str, str]
) -> pd.DataFrame:
    """Per-sample rows (no aggregation) from group_intervention_lifted_freq.csv (see
    run_group_intervention_eval) -- the whole-cluster forced-on/off counterpart to
    build_intervention_sample_df's single-concept result, kept in its own dataframe/plot since
    it's a different, weaker claim (steering toward a theme, not single-concept attribution).
    config_hash carried through for aggregate_across_seeds' two-level aggregation (see
    build_intervention_sample_df's docstring)."""
    frames = []
    for run in runs:
        group = run["group_intervention_lifted_freq"]
        if group is None or group.empty:
            continue
        frames.append(
            group.assign(run=run_labels[run["config_hash"]], config_hash=run["config_hash"])
        )
    if not frames:
        return pd.DataFrame(columns=["run", "config_hash", "sample_idx", "variant", "lifted_freq"])
    return pd.concat(frames, ignore_index=True)


def build_group_intervention_perplexity_df(
    runs: list[dict], run_labels: dict[str, str]
) -> pd.DataFrame:
    """Per-sample rows (no aggregation) from group_intervention_perplexity.csv -- three
    variants per sample: "natural" (the actually generated, unforced continuation's own
    fluency), "on"/"off" (that SAME sequence's counterfactual perplexity under the cluster
    forced to 1/0 -- see _lifted_token_prob_mass). "natural" is the reference point: on/off
    perplexity much higher than it is the fluency cost of the intervention itself. config_hash
    carried through for aggregate_across_seeds' two-level aggregation (see
    build_intervention_sample_df's docstring)."""
    frames = []
    for run in runs:
        ppl = run["group_intervention_perplexity"]
        if ppl is None or ppl.empty:
            continue
        frames.append(
            ppl.assign(run=run_labels[run["config_hash"]], config_hash=run["config_hash"])
        )
    if not frames:
        return pd.DataFrame(columns=["run", "config_hash", "sample_idx", "variant", "perplexity"])
    return pd.concat(frames, ignore_index=True)


def build_model_colors(run_labels: set) -> dict:
    """Assigns each model a fixed categorical color, stable across plots/filters."""
    ordered_names = list(MODEL_LABELS.values())
    remaining = sorted(run_labels - set(ordered_names))
    ordered = [name for name in ordered_names if name in run_labels] + remaining
    return {
        name: CATEGORICAL_PALETTE[i % len(CATEGORICAL_PALETTE)]
        for i, name in enumerate(ordered)
    }


def style_axes(ax, output_label: str, log_scale: bool = False) -> None:
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linewidth=1, color=GRIDLINE)
    ax.xaxis.grid(False)
    sns.despine(ax=ax, top=True, right=True)
    ax.set_xlabel("")
    ax.set_ylabel(latex_escape(output_label), color=PRIMARY_INK)
    if log_scale:
        ax.set_yscale("log")
        ax.yaxis.grid(True, which="minor", linewidth=0.5, color=GRIDLINE, alpha=0.6)
    ax.tick_params(axis="x", rotation=30)
    for label in ax.get_xticklabels():
        label.set_ha("right")
        label.set_text(latex_escape(label.get_text()))


def plot_combined_metric_group(
    df: pd.DataFrame, metrics: tuple, output_dir: str, model_colors: dict
) -> None:
    """One grouped barplot for a (base_metric, variant_metric) pair: each model gets both
    bars tucked together (same color, variant hatched) if it has both metrics, else one bar.
    """
    base_metric, variant_metric, hatch_base = metrics
    hatched_metric = base_metric if hatch_base else variant_metric
    solid_metric = variant_metric if hatch_base else base_metric
    sub = df[df["metric"].isin((base_metric, variant_metric))]
    if sub.empty:
        return

    ordered_models = [m for m in model_colors if m in sub["run"].unique()]
    base_models = set(sub.loc[sub["metric"] == base_metric, "run"])
    variant_models = set(sub.loc[sub["metric"] == variant_metric, "run"])
    paired_models = base_models & variant_models
    has_variant = bool(variant_models)

    fig, ax = plt.subplots(figsize=figsize(len(ordered_models), 5.5))
    show_bar_labels = base_metric in BAR_LABEL_METRICS or variant_metric in BAR_LABEL_METRICS

    # Paired models: let seaborn's own dodge+gap place the two bars (no manual x math).
    if paired_models:
        sns.barplot(
            data=sub[sub["run"].isin(paired_models)],
            x="run",
            y="value",
            order=ordered_models,
            hue="metric",
            hue_order=[base_metric, variant_metric],
            dodge=True,
            gap=PAIR_GAP,
            width=BAR_WIDTH * 2 / (1 - PAIR_GAP),
            legend=False,
            ax=ax,
            **SEED_ERRORBAR_KWS,
        )
        # Only remaining job: color by model (not by hue) and hatch the hatched_metric container.
        for metric, container in zip((base_metric, variant_metric), ax.containers):
            is_hatched = metric == hatched_metric
            models_in_container = [m for m in ordered_models if m in paired_models]
            for patch, model in zip(container.patches, models_in_container):
                patch.set_facecolor(model_colors[model])
                patch.set_hatch(VARIANT_HATCH if is_hatched else None)
                patch.set_edgecolor(PRIMARY_INK if is_hatched else model_colors[model])
                patch.set_linewidth(0.6 if is_hatched else 0)
            if show_bar_labels:
                ax.bar_label(
                    container,
                    fmt="%.3f",
                    color=SECONDARY_INK,
                    padding=3,
                    fontsize=BAR_LABEL_FONTSIZE,
                )

    # Solo models (only the base metric): plain centered bars, same width as any other chart.
    # A model that somehow had only the variant metric would be dropped here -- doesn't happen
    # in practice, since every METRIC_GROUPS variant is reported alongside its base metric.
    # SOLO_HATCH_MODELS flags a model whose bar is computed by a different mechanism than
    # everyone else's (currently just Steerling's causal_concept_effect, see its module-level
    # comment) -- same metric slot, hatched instead of a separate bar, since there's nothing to
    # pair it against here.
    solo_models = [m for m in ordered_models if m not in paired_models]
    hatch_models = SOLO_HATCH_MODELS.get(base_metric, set())
    has_solo_hatch = False
    if solo_models:
        solo_sub = sub[sub["run"].isin(solo_models) & (sub["metric"] == base_metric)]
        sns.barplot(
            data=solo_sub,
            x="run",
            y="value",
            order=ordered_models,
            dodge=False,
            width=BAR_WIDTH,
            legend=False,
            ax=ax,
            **SEED_ERRORBAR_KWS,
        )
        container = ax.containers[-1]
        for patch, model in zip(container.patches, solo_models):
            is_hatched = model in hatch_models
            patch.set_facecolor(model_colors[model])
            patch.set_hatch(INJECTED_HATCH if is_hatched else None)
            patch.set_edgecolor(PRIMARY_INK if is_hatched else model_colors[model])
            patch.set_linewidth(0.6 if is_hatched else 0)
            has_solo_hatch = has_solo_hatch or is_hatched
        if show_bar_labels:
            ax.bar_label(
                container, fmt="%.3f", color=SECONDARY_INK, padding=3, fontsize=BAR_LABEL_FONTSIZE
            )

    # Axis title uses solid_metric's label, not base_metric's -- base_metric is the hatched
    # (concept-only) one in 2 of 3 METRIC_GROUPS pairs, which would mislabel an axis covering
    # both bars.
    style_axes(
        ax,
        METRIC_LABELS.get(solid_metric, solid_metric),
        log_scale=base_metric in LOG_SCALE_METRICS or variant_metric in LOG_SCALE_METRICS,
    )

    if has_variant or has_solo_hatch:
        legend_handles = [
            Patch(
                facecolor=MUTED_INK,
                edgecolor=MUTED_INK,
                label=latex_escape(METRIC_LABELS.get(solid_metric, solid_metric)),
            ),
        ]
        if has_variant:
            legend_handles.append(
                Patch(
                    facecolor=MUTED_INK,
                    edgecolor=PRIMARY_INK,
                    hatch=VARIANT_HATCH,
                    linewidth=0.6,
                    label=latex_escape(METRIC_LABELS.get(hatched_metric, hatched_metric)),
                )
            )
        if has_solo_hatch:
            legend_handles.append(
                Patch(
                    facecolor=MUTED_INK,
                    edgecolor=PRIMARY_INK,
                    hatch=INJECTED_HATCH,
                    linewidth=0.6,
                    label="Injected intervention (Steerling)",
                )
            )
        # Figure-level legend in a hard-reserved bottom strip (rect below), not an axes-relative
        # bbox_to_anchor -- tight_layout() resizes the axes to fit everything in the figure's
        # fixed size, so an axes-relative anchor fraction and the axes it's relative to shrink
        # together, leaving the rendered gap unchanged no matter how far the fraction is pushed.
        fig.legend(
            handles=legend_handles,
            frameon=False,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.0),
            ncol=min(LEGEND_NCOL, len(legend_handles)),
            fontsize=17,
        )
        fig.tight_layout(rect=(0, LEGEND_MARGIN, 1, 1))
    else:
        fig.tight_layout(rect=(0, LEGEND_MARGIN, 1, 1))
    suffix = "_combined" if (has_variant or has_solo_hatch) else ""
    fname = base_metric.replace("/", "_") + suffix
    savefig(fig, os.path.join(output_dir, fname), dpi=200)
    plt.close(fig)


def aggregate_across_seeds(
    df: pd.DataFrame, value_col: str, out_col: str, within_seed_agg: str = "mean"
) -> pd.DataFrame:
    """Two-level aggregation for per-sample CSV data spanning seed replicates of the same model
    (config_hash is carried through by build_intervention_sample_df/build_group_intervention_df/
    build_group_intervention_perplexity_df specifically so this has something to group by):

    1) Within each (run, config_hash, variant) -- i.e. one seed's own n=64 samples -- collapse to
       a single point estimate. within_seed_agg="mean" for the roughly symmetric/light-tailed
       metrics; "median" for group-concept "on" perplexity specifically, where a handful of
       samples whose natural continuation genuinely never expressed the forced cluster's theme at
       all (confirmed via per-token NLL: the elevated loss is diffuse across most of the 40
       scored tokens, not a single underflowing token) blow the mean up 100-1000x -- a real, not
       broken, tail a mean badly misrepresents.
    2) Across the (now one-per-seed) point estimates sharing a (run, variant), report mean +/-
       STD_MULTIPLIER sample std as the error bar. This is seed-to-seed variability -- a
       different and more interesting claim than a within-run sampling-noise CI on n=64 raw
       samples (does the model vary across random init/data order, not how noisy is one run's
       generation sample).

    With exactly one seed per (run, variant) -- true for every run before the seed sweep existed
    -- step 2 degenerates to that seed's own point estimate with a zero-length error bar,
    identical to what every plot showed before multi-seed data existed.
    """
    within_seed = (
        df.groupby(["run", "config_hash", "variant"])[value_col]
        .agg(within_seed_agg)
        .reset_index()
    )
    rows = []
    for (run, variant), group in within_seed.groupby(["run", "variant"]):
        vals = group[value_col]
        n = len(vals)
        mean = vals.mean()
        std = vals.std(ddof=1) * STD_MULTIPLIER if n > 1 else 0.0
        rows.append(
            {
                "run": run,
                "variant": variant,
                out_col: mean,
                "lo": max(0.0, mean - std),
                "hi": mean + std,
                "n": n,
            }
        )
    return pd.DataFrame(rows)


def compute_intervention_prob_df(df: pd.DataFrame) -> pd.DataFrame:
    """Per (run, variant): lifted-token probability mass (the counterfactual logit-level score
    _lifted_token_prob_mass computes on a FIXED sequence under each concept condition -- see
    run_intervention_eval), aggregated across seeds (see aggregate_across_seeds).

    Unlike the sampled-text matching this replaced, this is a continuous softmax probability
    that's essentially never exactly zero, so a hit-rate/Wilson-interval treatment ("did it show
    up at all") no longer distinguishes anything -- the mean itself is now the informative,
    directly comparable quantity.
    """
    return aggregate_across_seeds(df, "lifted_freq", "mean_prob")


def plot_intervention_lifted_freq_by_model(
    df: pd.DataFrame, output_dir: str, model_colors: dict
) -> None:
    """Paired bar chart: mean lifted-token probability mass (see compute_intervention_prob_df),
    the chosen concept forced to 1 ("natural" row label, kept for CSV-merge compatibility -- see
    run_intervention_eval) vs forced to 0 ("suppressed"), both scored on the same fixed
    continuation, per model, with a normal-approximation 95% CI. A model with real causal
    steering shows its "forced to 1" bar taller than its "forced to 0" bar.
    """
    if df.empty:
        return

    prob_df = compute_intervention_prob_df(df)
    if prob_df.empty:
        return

    off_color, on_color = BASELINE, CATEGORICAL_PALETTE[0]
    palette = {"suppressed": off_color, "natural": on_color}
    hue_order = ["suppressed", "natural"]
    # Older runs' intervention CSVs predate this eval's redesign (some carry the "baseline"/
    # "intervened" force-to-1-on-an-unrelated-prompt methodology, others the sampled-text-match
    # "natural"/"suppressed" methodology this replaced) -- different, no-longer-comparable scales
    # from the current counterfactual-probability-mass one, not just a renaming. Drop them from
    # this plot rather than mixing incompatible methodologies in one bar chart.
    prob_df = prob_df[prob_df["variant"].isin(hue_order)]
    if prob_df.empty:
        return
    ordered_models = [m for m in model_colors if m in prob_df["run"].unique()]

    fig, ax = plt.subplots(figsize=figsize(len(ordered_models), 5.5))
    sns.barplot(
        data=prob_df,
        x="run",
        y="mean_prob",
        hue="variant",
        order=ordered_models,
        hue_order=hue_order,
        palette=palette,
        width=BAR_WIDTH * 2 / (1 - PAIR_GAP),
        gap=PAIR_GAP,
        legend=False,
        ax=ax,
    )

    # Asymmetric CI, drawn at each bar's actual (dodged) x-center -- sns.barplot has no
    # asymmetric-errorbar option, so the bars are drawn plain and the CI overlaid manually.
    for variant, container in zip(hue_order, ax.containers):
        sub = prob_df[prob_df["variant"] == variant].set_index("run").reindex(ordered_models)
        xs = [patch.get_x() + patch.get_width() / 2 for patch in container.patches]
        ax.errorbar(
            xs,
            sub["mean_prob"],
            yerr=[sub["mean_prob"] - sub["lo"], sub["hi"] - sub["mean_prob"]],
            fmt="none",
            ecolor=PRIMARY_INK,
            elinewidth=1.2,
            capsize=3,
            capthick=1.2,
            zorder=3,
        )

    style_axes(ax, "Mean Lifted-Token Mass")

    legend_handles = [
        Patch(facecolor=off_color, edgecolor=off_color, label="Concept forced to 0"),
        Patch(facecolor=on_color, edgecolor=on_color, label="Concept forced to 1"),
    ]
    fig.legend(
        handles=legend_handles,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=min(LEGEND_NCOL, len(legend_handles)),
        fontsize=17,
    )
    fig.tight_layout(rect=(0, LEGEND_MARGIN, 1, 1))
    savefig(
        fig,
        os.path.join(output_dir, "intervention_lifted_freq_by_model"),
        dpi=200,
    )
    plt.close(fig)


def plot_group_intervention_barplot(
    df: pd.DataFrame, output_dir: str, model_colors: dict
) -> None:
    """Grouped bar chart: mean group-concept intervention lifted-token probability mass (see
    run_group_intervention_eval/build_group_intervention_df), aggregated across seeds (see
    aggregate_across_seeds), one bar for "forced off" and one for "forced on" per model. A model
    with real thematic steering shows its "on" bar risen above its "off" bar.
    """
    if df.empty:
        return

    freq_df = aggregate_across_seeds(df, "lifted_freq", "mean_freq")
    if freq_df.empty:
        return

    off_color, on_color = BASELINE, CATEGORICAL_PALETTE[0]
    palette = {"off": off_color, "on": on_color}
    hue_order = ["off", "on"]
    ordered_models = [m for m in model_colors if m in freq_df["run"].unique()]

    fig, ax = plt.subplots(figsize=figsize(len(ordered_models), 5.5))
    sns.barplot(
        data=freq_df,
        x="run",
        y="mean_freq",
        hue="variant",
        order=ordered_models,
        hue_order=hue_order,
        palette=palette,
        width=BAR_WIDTH * 2 / (1 - PAIR_GAP),
        gap=PAIR_GAP,
        legend=False,
        ax=ax,
    )

    # Every model in ordered_models logs both "off" and "on" (run_group_intervention_eval
    # appends them unconditionally) -- so, unlike plot_combined_metric_group, no paired/solo
    # split is needed: each container's patches line up 1:1 with ordered_models. INJECTED_MODELS
    # (Steerling) gets both its bars hatched: query_next_token's concept-evidence override is an
    # architectural no-op for it, so run_group_intervention_eval computes its "off"/"on" rows via
    # embedding-direction injection instead (+-gamma) -- same variant names, different
    # computation, flagged rather than added as separate bars.
    has_injected = False
    for variant, container in zip(hue_order, ax.containers):
        sub = freq_df[freq_df["variant"] == variant].set_index("run").reindex(ordered_models)
        xs = [patch.get_x() + patch.get_width() / 2 for patch in container.patches]
        for patch, model in zip(container.patches, ordered_models):
            if model in INJECTED_MODELS:
                patch.set_hatch(INJECTED_HATCH)
                patch.set_edgecolor(PRIMARY_INK)
                patch.set_linewidth(0.6)
                has_injected = True
        ax.errorbar(
            xs,
            sub["mean_freq"],
            yerr=[sub["mean_freq"] - sub["lo"], sub["hi"] - sub["mean_freq"]],
            fmt="none",
            ecolor=PRIMARY_INK,
            elinewidth=1.2,
            capsize=3,
            capthick=1.2,
            zorder=3,
        )

    style_axes(ax, "Group Lifted-Token Mass")

    legend_handles = [
        Patch(facecolor=off_color, edgecolor=off_color, label="Cluster forced to 0"),
        Patch(facecolor=on_color, edgecolor=on_color, label="Cluster forced to 1"),
    ]
    if has_injected:
        legend_handles.append(
            Patch(
                facecolor=MUTED_INK,
                edgecolor=PRIMARY_INK,
                hatch=INJECTED_HATCH,
                linewidth=0.6,
                label="Injected intervention (Steerling)",
            )
        )
    fig.legend(
        handles=legend_handles,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=min(LEGEND_NCOL, len(legend_handles)),
        fontsize=17,
    )
    fig.tight_layout(rect=(0, LEGEND_MARGIN, 1, 1))
    savefig(
        fig,
        os.path.join(output_dir, "group_intervention_lifted_freq_by_model"),
        dpi=200,
    )
    plt.close(fig)


def plot_group_intervention_perplexity_by_model(
    df: pd.DataFrame, output_dir: str, model_colors: dict
) -> None:
    """Grouped bar chart: perplexity of the group-concept intervention's three variants --
    "natural" (the actually generated, unforced continuation's own fluency, the reference
    point) vs "off"/"on" (that SAME sequence's counterfactual perplexity under the cluster
    forced to 0/1 -- see _lifted_token_prob_mass) -- per model, aggregated across seeds (see
    aggregate_across_seeds) with within_seed_agg="median" rather than "mean" (unlike every
    other intervention-eval plot): "on" is genuinely heavy-tailed within a single seed, not
    broken -- a handful of samples whose natural continuation never expressed the forced
    cluster's theme at all become diffusely improbable across nearly every scored token (checked
    directly: not a single underflowing token), which can inflate a seed's own mean 100-1000x
    over its median. The error bar across seeds is still a plain std of each seed's median. How
    far "off"/"on" rise above "natural" is the fluency cost of forcing the intervention.
    """
    if df.empty:
        return

    ppl_df = aggregate_across_seeds(df, "perplexity", "median_ppl", within_seed_agg="median")
    if ppl_df.empty:
        return

    natural_color = BASELINE
    off_color, on_color = CATEGORICAL_PALETTE[0], CATEGORICAL_PALETTE[1]
    palette = {"natural": natural_color, "off": off_color, "on": on_color}
    hue_order = ["natural", "off", "on"]
    ordered_models = [m for m in model_colors if m in ppl_df["run"].unique()]

    fig, ax = plt.subplots(figsize=figsize(len(ordered_models), 5.5))
    sns.barplot(
        data=ppl_df,
        x="run",
        y="median_ppl",
        hue="variant",
        order=ordered_models,
        hue_order=hue_order,
        palette=palette,
        width=BAR_WIDTH * len(hue_order) / (1 - PAIR_GAP),
        gap=PAIR_GAP,
        legend=False,
        ax=ax,
    )

    for variant, container in zip(hue_order, ax.containers):
        sub = ppl_df[ppl_df["variant"] == variant].set_index("run").reindex(ordered_models)
        # A genuinely infinite median_ppl (e.g. forcing a cluster off makes a model assign ~0
        # probability to the actual continuation for over half its samples) has no finite bar
        # height for seaborn to draw -- it silently omits that patch rather than raising, so
        # container.patches is shorter than ordered_models and no longer lines up by position.
        # Drop the same (non-finite) rows from sub so xs/yerr still match 1:1 with what's drawn.
        sub = sub[np.isfinite(sub["median_ppl"])]
        xs = [patch.get_x() + patch.get_width() / 2 for patch in container.patches]
        ax.errorbar(
            xs,
            sub["median_ppl"],
            yerr=[sub["median_ppl"] - sub["lo"], sub["hi"] - sub["median_ppl"]],
            fmt="none",
            ecolor=PRIMARY_INK,
            elinewidth=1.2,
            capsize=3,
            capthick=1.2,
            zorder=3,
        )

    style_axes(ax, "Group Intervention Perplexity", log_scale=True)

    legend_handles = [
        Patch(facecolor=natural_color, edgecolor=natural_color, label="Natural (no override)"),
        Patch(facecolor=off_color, edgecolor=off_color, label="Cluster forced to 0"),
        Patch(facecolor=on_color, edgecolor=on_color, label="Cluster forced to 1"),
    ]
    fig.legend(
        handles=legend_handles,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=min(LEGEND_NCOL, len(legend_handles)),
        fontsize=17,
    )
    fig.tight_layout(rect=(0, LEGEND_MARGIN, 1, 1))
    savefig(
        fig,
        os.path.join(output_dir, "group_intervention_perplexity_by_model"),
        dpi=200,
    )
    plt.close(fig)


def plot_tradeoff(runs: list[dict], run_labels: dict, output_dir: str, model_colors: dict) -> None:
    """Scatter: group intervention effect (mean lifted mass on - off) vs val perplexity, mean
    +/- STD_MULTIPLIER std across seeds on both axes. Models without a bottleneck sit at effect 0.
    """
    rows = []
    for run in runs:
        metrics = run["metrics"].set_index("metric")["value"]
        ppl = metrics.get("val/perplexity_residual", metrics.get("val/perplexity"))
        group = run["group_intervention_lifted_freq"]
        effect = 0.0
        if group is not None and not group.empty:
            means = group.groupby("variant")["lifted_freq"].mean()
            effect = means["on"] - means["off"]
        rows.append({"run": run_labels[run["config_hash"]], "ppl": ppl, "effect": effect})
    agg = pd.DataFrame(rows).groupby("run").agg(["mean", "std"]).fillna(0.0)
    for col in ("effect", "ppl"):
        agg[(col, "std")] *= STD_MULTIPLIER
    ordered_models = [m for m in model_colors if m in agg.index]

    fig, ax = plt.subplots(figsize=(7, 5.5))
    for model in ordered_models:
        r = agg.loc[model]
        hollow = model in INJECTED_MODELS
        ax.errorbar(
            r[("effect", "mean")],
            r[("ppl", "mean")],
            xerr=r[("effect", "std")],
            yerr=r[("ppl", "std")],
            fmt="o",
            markersize=10,
            color=model_colors[model],
            markerfacecolor=SURFACE if hollow else model_colors[model],
            markeredgewidth=2,
            ecolor=PRIMARY_INK,
            elinewidth=1.2,
            capsize=3,
            label=model,
            zorder=3,
        )

    # Pareto front: higher effect, lower perplexity is better.
    points = sorted(
        ((agg.loc[m, ("effect", "mean")], agg.loc[m, ("ppl", "mean")]) for m in ordered_models),
        reverse=True,
    )
    front, best_ppl = [], float("inf")
    for x, y in points:
        if y < best_ppl:
            front.append((x, y))
            best_ppl = y
    ax.plot(*zip(*front), linestyle="--", color=MUTED_INK, linewidth=1.2, zorder=2)

    ax.set_yscale("log")
    ax.set_xlabel(r"Group Intervention Effect ($\uparrow$)")
    ax.set_ylabel(r"Perplexity ($\downarrow$)")
    ax.grid(True, axis="both")
    sns.despine(ax=ax)
    fig.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=3,
        fontsize=17,
    )
    fig.tight_layout(rect=(0, LEGEND_MARGIN, 1, 1))
    savefig(fig, os.path.join(output_dir, "tradeoff_effect_vs_perplexity"), dpi=200)
    plt.close(fig)


def plot_metrics(df: pd.DataFrame, output_dir: str, model_colors: dict) -> None:
    os.makedirs(output_dir, exist_ok=True)

    for pair in METRIC_GROUPS:
        plot_combined_metric_group(df, pair, output_dir, model_colors)

    for metric, group in df.groupby("metric"):
        if metric in GROUPED_METRICS:
            continue
        order = [m for m in model_colors if m in group["run"].unique()]
        fig, ax = plt.subplots(figsize=figsize(len(order), 5.5))
        sns.barplot(
            data=group,
            x="run",
            y="value",
            order=order,
            hue="run",
            palette=model_colors,
            legend=False,
            width=BAR_WIDTH,
            ax=ax,
            **SEED_ERRORBAR_KWS,
        )

        if metric in BAR_LABEL_METRICS:
            for container in ax.containers:
                ax.bar_label(
                    container,
                    fmt="%.3f",
                    color=SECONDARY_INK,
                    padding=3,
                    fontsize=BAR_LABEL_FONTSIZE,
                )

        style_axes(ax, METRIC_LABELS.get(metric, metric), log_scale=metric in LOG_SCALE_METRICS)

        fig.tight_layout(rect=(0, LEGEND_MARGIN, 1, 1))
        fname = metric.replace("/", "_")
        savefig(fig, os.path.join(output_dir, fname), dpi=200)
        plt.close(fig)


def main():
    runs = discover_runs(CHECKPOINTS_DIR)
    runs = [
        r
        for r in runs
        if matches_filters(r["cfg"], FILTERS) and r["config_hash"] not in EXCLUDE_HASHES
    ]
    if not runs:
        print("No runs found under", CHECKPOINTS_DIR, "matching FILTERS.")
        return

    run_labels = compute_run_labels(runs)
    model_colors = build_model_colors(set(run_labels.values()))

    df = build_dataframe(runs, run_labels)
    plot_metrics(df, OUTPUT_DIR, model_colors)
    n_plots = df["metric"].nunique()

    intervention_df = build_intervention_sample_df(runs, run_labels)
    plot_intervention_lifted_freq_by_model(intervention_df, OUTPUT_DIR, model_colors)
    if not intervention_df.empty:
        n_plots += 1

    group_intervention_df = build_group_intervention_df(runs, run_labels)
    plot_group_intervention_barplot(group_intervention_df, OUTPUT_DIR, model_colors)
    if not group_intervention_df.empty:
        n_plots += 1

    group_ppl_df = build_group_intervention_perplexity_df(runs, run_labels)
    plot_group_intervention_perplexity_by_model(group_ppl_df, OUTPUT_DIR, model_colors)
    if not group_ppl_df.empty:
        n_plots += 1

    plot_tradeoff(runs, run_labels, OUTPUT_DIR, model_colors)
    n_plots += 1

    print(f"Wrote {n_plots} plots (PNG+PDF) to {OUTPUT_DIR}/ for {len(runs)} runs.")


if __name__ == "__main__":
    main()
