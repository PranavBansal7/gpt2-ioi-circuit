"""Paired estimates and the held-out SAE intervention figure."""

from pathlib import Path

import numpy as np


FEATURE_COUNTS = (1, 2, 4, 8, 16)
BASELINES = ("clean", "corrupted", "full_residual", "all_features")
OUTCOMES = (
    "logit_gap",
    "clean_io_choice_fraction",
    "subject_to_io_flip_fraction",
    "io_attention",
    "subject_attention",
    "attention_contrast",
)


def _outcomes(observation, corrupted_gap):
    gap, io, subject = (
        np.asarray(observation[key], dtype=np.float64)
        for key in ("logit_gap", "io_attention", "subject_attention")
    )
    if any(values.shape != corrupted_gap.shape for values in (gap, io, subject)):
        raise ValueError("Each observation must contain one measurement per oriented prompt")
    if not all(np.isfinite(values).all() for values in (gap, io, subject)):
        raise ValueError("Observations must contain finite values")
    return np.column_stack((
        gap, gap > 0, (corrupted_gap < 0) & (gap > 0), io, subject, io - subject
    ))


def _interval(estimates):
    # Row zero is the observed statistic, followed by the bootstrap draws.
    draws = estimates[1:][np.isfinite(estimates[1:])]
    point = float(estimates[0]) if np.isfinite(estimates[0]) else None
    interval = np.quantile(draws, [0.025, 0.975]).tolist() if len(draws) else None
    return {"estimate": point, "ci95": interval}


def summarize(observations, pair_ids, *, bootstrap_draws, seed):
    """Aggregate held-out observations using the same resampled pairs for every condition.

    Each pair has two rows with opposite clean roles. Random feature draws are
    averaged within each oriented prompt before resampling. Draws stay fixed.
    """
    grouped_rows = {}
    for row, pair_id in enumerate(pair_ids):
        grouped_rows.setdefault(pair_id, []).append(row)
    if not grouped_rows or any(len(rows) != 2 for rows in grouped_rows.values()):
        raise ValueError("Every matched pair must contain two oriented prompts")
    if bootstrap_draws < 1:
        raise ValueError("bootstrap_draws must be positive")
    pairs = np.asarray(list(grouped_rows.values()))
    n_pairs = len(pairs)
    rng = np.random.default_rng(seed)
    sampled_pairs = rng.integers(n_pairs, size=(bootstrap_draws, n_pairs))
    weights = np.empty((bootstrap_draws + 1, n_pairs))
    weights[0] = 1.0
    for index, sampled in enumerate(sampled_pairs, start=1):
        weights[index] = np.bincount(sampled, minlength=n_pairs)
    weights /= n_pairs

    corrupted_gap = np.asarray(observations["corrupted"]["logit_gap"], dtype=np.float64)
    if corrupted_gap.shape != (2 * n_pairs,):
        raise ValueError("Corrupted logit gaps must have one entry per oriented prompt")

    def means(values):
        return weights @ values[pairs].mean(axis=1)

    corrupted = means(_outcomes(observations["corrupted"], corrupted_gap))
    clean = means(_outcomes(observations["clean"], corrupted_gap))
    gap_span = clean[:, 0] - corrupted[:, 0]
    usable_span = np.abs(gap_span) > 1e-12

    def metrics(sample_means, reference):
        changes = sample_means - reference
        recovery = np.divide(
            changes[:, 0], gap_span, out=np.full_like(gap_span, np.nan), where=usable_span
        )
        return {
            **dict(zip(OUTCOMES, map(_interval, sample_means.T))),
            "normalized_recovery": _interval(recovery),
            "logit_gap_change": _interval(changes[:, 0]),
            "clean_io_choice_fraction_change": _interval(changes[:, 1]),
            "io_attention_change": _interval(changes[:, 3]),
            "subject_attention_change": _interval(changes[:, 4]),
            "attention_contrast_change": _interval(changes[:, 5]),
        }

    baseline_means = {"clean": clean, "corrupted": corrupted}
    for key in ("full_residual", "all_features"):
        baseline_means[key] = means(_outcomes(observations[key], corrupted_gap))
    top, random, comparisons = {}, {}, {}
    changes = (
        "normalized_recovery", "logit_gap_change", "clean_io_choice_fraction_change",
        "io_attention_change", "subject_attention_change", "attention_contrast_change",
    )
    for count in FEATURE_COUNTS:
        selected = means(_outcomes(observations["top"][count], corrupted_gap))
        random_draws = np.asarray([
            _outcomes(draw, corrupted_gap) for draw in observations["random"][count]
        ])
        if len(random_draws) == 0:
            raise ValueError(f"No random feature draws for budget {count}")
        random_mean = means(random_draws.mean(axis=0))
        key = str(count)
        top[key] = metrics(selected, corrupted)
        random[key] = metrics(random_mean, corrupted)
        random[key]["draw_estimates"] = [
            dict(zip(OUTCOMES, draw.tolist())) for draw in random_draws.mean(axis=1)
        ]
        comparison = metrics(selected, random_mean)
        comparisons[key] = {metric: comparison[metric] for metric in changes}

    return {
        "pair_count": n_pairs,
        "oriented_prompt_count": 2 * n_pairs,
        "bootstrap": {
            "seed": seed,
            "draws": bootstrap_draws,
            "recovery_draws_with_nonzero_clean_corrupted_span": int(usable_span[1:].sum()),
            "clean_corrupted_logit_gap_span": _interval(gap_span),
        },
        "baselines": {key: metrics(baseline_means[key], corrupted) for key in BASELINES},
        "top": top,
        "random": random,
        "top_minus_random": comparisons,
    }


def plot(summary, output_path):
    """Render logit-gap recovery and L9H9 attention shifts with pair-bootstrap intervals."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10.5, 4.7), facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2)
    figure.subplots_adjust(left=0.09, right=0.97, bottom=0.25, top=0.75, wspace=0.27)
    figure.suptitle("Patching SAE features at GPT-2 Small’s layer 9", x=0.09, y=0.97,
                    ha="left", fontweight="bold", fontsize=17, color="#142131")
    figure.text(0.09, 0.88, f"END-token intervention on {summary['pair_count']} pairs with held-out names and templates",
                fontsize=10, color="#475569")
    panels = (
        ("A  IO–subject logit gap", "normalized_recovery", "Clean–corrupted gap recovered (%)"),
        ("B  L9H9 first-mention attention", "attention_contrast_change", "IO − subject attention shift (pp)"),
    )
    curves = (("top", "Selected features", "#0072B2", "o"),
              ("random", "Frequency-matched random", "#D55E00", "s"))
    references = (("full_residual", "Full residual", "#6A4C93", "--"),
                  ("all_features", "All SAE features", "#16806C", "-."),
                  ("clean", "Clean prompt", "#576574", ":"),
                  ("corrupted", "Corrupted (no edit)", "#9BA6B1", "-"))
    x = np.arange(len(FEATURE_COUNTS))
    for ax, (title, metric, ylabel) in zip(axes, panels):
        ax.set_title(title, loc="left", fontweight="bold", pad=9, color="#142131")
        ax.set_xlabel("SAE features transferred")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, FEATURE_COUNTS)
        ax.set_xlim(-0.38, len(x) - 0.62)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#AEB9C4")
        ax.grid(axis="y", color="#E4E9EE", linewidth=0.8)
        ax.set_axisbelow(True)

        for key, label, color, style in references:
            stat = summary["baselines"][key][metric]
            if stat["estimate"] is None:
                continue
            ax.axhline(100 * stat["estimate"], color=color, linestyle=style, linewidth=1.4, label=label)
            if stat["ci95"] is not None:
                low, high = stat["ci95"]
                ax.axhspan(100 * low, 100 * high, color=color, alpha=0.09, linewidth=0)

        for offset, (key, label, color, marker) in zip((-0.055, 0.055), curves):
            stats = [summary[key][str(count)][metric] for count in FEATURE_COUNTS]
            values = [100 * stat["estimate"] if stat["estimate"] is not None else np.nan for stat in stats]
            ax.plot(x + offset, values, color=color, marker=marker, linewidth=2,
                    markersize=5, label=label, zorder=3)
            for xpos, stat in zip(x + offset, stats):
                if stat["ci95"] is not None:
                    low, high = 100 * np.asarray(stat["ci95"])
                    ax.vlines(xpos, low, high, color=color, linewidth=1, zorder=2)
                    ax.hlines((low, high), xpos - 0.045, xpos + 0.045, color=color, linewidth=1, zorder=2)

    handles, labels = axes[1].get_legend_handles_labels()
    legend = dict(zip(labels, handles))
    order = [config[1] for config in (*curves, *references) if config[1] in legend]
    figure.legend([legend[label] for label in order], order, frameon=False,
                  ncol=3, loc="lower center", bbox_to_anchor=(0.53, 0.065), fontsize=9)
    figure.text(
        0.09, 0.04,
        "Attention shifts are relative to corrupted. Intervals show 95% paired bootstrap CIs. Random curves average fixed draws.",
        fontsize=8, color="#475569",
    )
    figure.savefig(Path(output_path), dpi=180)
