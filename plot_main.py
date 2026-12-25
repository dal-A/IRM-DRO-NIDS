"""Rebuild the primary NSL-KDD panels from the reported tables."""
from collections import defaultdict
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

MODELS = {"balanced_logistic": "Balanced Logistic", "group_dro": "Group-DRO",
          "irm_only": "IRM-only", "irm_dro": "IRM+DRO"}
def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def numeric(value):
    return None if value in ("", "NA", "null", None) else float(value)


def key(row, fields):
    return tuple(row[k] for k in fields)


def group(rows, fields):
    result = defaultdict(list)
    for row in rows:
        result[key(row, fields)].append(row)
    return result

MAIN_MODELS = ("balanced_logistic", "group_dro", "irm_dro")
STYLE = {
    "balanced_logistic": ("#A34817", "s", "--"),
    "group_dro": ("#24659B", "^", "-."),
    "irm_only": ("#81518C", "D", ":"),
    "irm_dro": ("#097668", "o", "-"),
}
SCORES = ("macro_f1", "alarm_fpr", "r2l_recall", "r2l_f1", "u2r_recall", "u2r_f1")
TITLE = {"accuracy": "Accuracy", "macro_f1": "Macro-F1", "alarm_fpr": "Alarm FPR",
         "r2l_recall": "R2L recall", "r2l_f1": "R2L F1", "u2r_recall": "U2R recall", "u2r_f1": "U2R F1",
         "precision": "Precision", "recall": "Recall", "f1": "F1",
         "record_risk_mean": "Mean risk", "worst_record_risk": "Worst risk",
         "q_next_max": "Max. q next"}
def set_style():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
        "xtick.labelsize": 7.3, "ytick.labelsize": 7.3, "legend.fontsize": 7.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.65,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "pdf.fonttype": 42, "svg.fonttype": "none",
        "svg.hashsalt": "irm-dro-s36-20261119", "figure.dpi": 150,
        "axes.unicode_minus": False,
    })


def canvas(rows, cols, height, *, left=0.11, bottom=0.24, wspace=0.36, hspace=0.48):
    fig, ax = plt.subplots(rows, cols, squeeze=False, figsize=(5.38, height))
    fig.subplots_adjust(left=left, right=0.977, top=0.86, bottom=bottom, wspace=wspace, hspace=hspace)
    return fig, list(ax.flat)


def format_panel(ax, title, index, direction="y"):
    ax.set_title(title, pad=8)
    ax.annotate(chr(97 + index), xy=(0, 1), xycoords="axes fraction", xytext=(0, 7),
                textcoords="offset points", ha="left", va="bottom", fontweight="bold", fontsize=9)
    ax.set_axisbelow(True)
    ax.grid(axis=direction, linewidth=0.5, color="#DFE4E8")


def legend(fig, models, note="Mean and 95% t interval (five seeds)"):
    handles = [Line2D([], [], color=STYLE[m][0], marker=STYLE[m][1], linestyle="None",
                      label=MODELS[m], markersize=4.4) for m in models]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.093),
               ncols=len(models), frameon=False, handletextpad=0.28, columnspacing=1.1)
    fig.text(0.5, 0.038, note, va="bottom", ha="center", fontsize=7.5, color="#40464A")


def plot_error(ax, model, x, y, low, high, *, horizontal=False, connect=False, markersize=4.3):
    color, marker, linestyle = STYLE[model]
    errors = np.array([np.subtract(y, low), np.subtract(high, y)]) if not horizontal else \
        np.array([np.subtract(x, low), np.subtract(high, x)])
    require(np.isfinite(errors).all() and np.all(errors >= 0), (model, x, y, low, high))
    container = ax.errorbar(x, y, xerr=errors if horizontal else None,
                            yerr=None if horizontal else errors,
                            color=color, marker=marker, linestyle=linestyle if connect else "none",
                            ms=markersize, lw=1, elinewidth=0.85, capsize=2.1, capthick=0.8)
    actual_x, actual_y = container.lines[0].get_data()
    require(np.array_equal(actual_x, x) and np.array_equal(actual_y, y), model)
    segments = container.lines[2][0].get_segments()
    axis = 0 if horizontal else 1
    require(np.allclose([s[:, axis] for s in segments], np.column_stack([low, high]),
                        rtol=1e-13, atol=1e-14), model)


def limits(ax, rows, *, horizontal=False, full=False):
    low = min(float(r["ci_low"]) for r in rows)
    high = max(float(r["ci_high"]) for r in rows)
    if full:
        low, high = min(0.0, low), max(1.0, high)
    padding = 0.08 * max(0.025, high - low)
    axis = ax.xaxis if horizontal else ax.yaxis
    setter = ax.set_xlim if horizontal else ax.set_ylim
    setter(low - padding, high + padding)
    axis.set_major_locator(MaxNLocator(nbins=4 if horizontal and not full else 5,
                                      steps=[1, 2, 2.5, 5, 10]))


def plot_model_points(ax, rows, *, group_labels=None, models=MAIN_MODELS):
    if group_labels is None:
        for i, m in enumerate(models):
            current = [r for r in rows if r["model"] == m]
            require(len(current) == 1, current)
            r = current[0]
            plot_error(ax, m, [float(r["mean"])], [i], [float(r["ci_low"])], [float(r["ci_high"])],
                       horizontal=True)
        ax.set_ylim(len(models) - 0.52, -0.48)
        ax.set_yticks(range(len(models)), [MODELS[m] for m in models])
        return
    label_field, ordered_groups, label_text, show_ticks = group_labels
    table = {(r[label_field], r["model"]): r for r in rows}
    require(len(table) == len(rows) == len(ordered_groups) * len(models), label_field)
    for m, shift in zip(models, np.linspace(-0.22, 0.22, len(models)), strict=True):
        selected = [table[g, m] for g in ordered_groups]
        plot_error(ax, m, [float(r["mean"]) for r in selected], np.arange(len(selected)) + shift,
                   [float(r["ci_low"]) for r in selected], [float(r["ci_high"]) for r in selected],
                   horizontal=True, markersize=3.6)
    ax.set_ylim(len(ordered_groups) - 0.5, -0.5)
    ax.set_yticks(range(len(ordered_groups)), label_text if show_ticks else [""] * len(ordered_groups))


def main_figure(rows):
    fig, axes = canvas(1, 3, 1.95, left=0.235, bottom=0.27, wspace=0.35)
    data = []
    for i, (ax, metric) in enumerate(zip(axes, ("accuracy", "macro_f1", "alarm_fpr"), strict=True)):
        selected = [r for r in rows if r["metric"] == metric]
        data.extend(selected)
        format_panel(ax, TITLE[metric], i, "x")
        plot_model_points(ax, selected)
        if i:
            ax.tick_params(axis="y", labelleft=False, length=0)
        limits(ax, selected, horizontal=True)
    fig.text(0.5, 0.038, "Mean and 95% t interval (five seeds)", ha="center", fontsize=7.5)
    return fig, data


def class_figure(rows):
    fig, axes = canvas(1, 3, 2.55, left=0.205, bottom=0.32, wspace=0.25)
    data = []
    class_ids = ("DoS", "Normal", "Probe", "R2L", "U2R")
    support = {r["class_label"]: int(r["support"]) for r in rows}
    labels = [f"{g} ({support[g]:,})" for g in class_ids]
    for i, (ax, metric) in enumerate(zip(axes, ("precision", "recall", "f1"), strict=True)):
        selected = [r for r in rows if r["metric"] == metric]
        data.extend(selected)
        format_panel(ax, TITLE[metric], i, "x")
        plot_model_points(ax, selected, group_labels=("class_label", class_ids, labels, i == 0))
        limits(ax, selected, horizontal=True, full=True)
        ax.set_xticks([0.0, 0.5, 1.0])
    legend(fig, MAIN_MODELS)
    return fig, data


def score_rows(rows, score):
    if score in {"r2l_f1", "u2r_f1"}:
        label = score[:3].upper()
        return [r for r in rows if r["metric"] == "f1" and r["class_label"] == label]
    return [r for r in rows if r["scope"] == "overall" and r["metric"] == score]


def score_figure(rows, kind):
    fig, axes = canvas(2, 3, 3.64, bottom=0.274 if kind != "ablation" else 0.248,
                       left=0.103, wspace=0.41, hspace=0.58)
    models = tuple(MODELS) if kind == "ablation" else MAIN_MODELS
    data = []
    for i, (ax, metric) in enumerate(zip(axes, SCORES, strict=True)):
        selected = score_rows(rows, metric)
        format_panel(ax, TITLE[metric], i)
        by_model = group(selected, ("model",))
        for j, m in enumerate(models):
            records = sorted(by_model[(m,)], key=lambda r: float(r[kind]) if kind != "ablation" else 0)
            xs = [float(r[kind]) * 100 for r in records] if kind != "ablation" else [j]
            ys, lows, highs = ([float(r[f]) for r in records] for f in ("mean", "ci_low", "ci_high"))
            plot_error(ax, m, xs, ys, lows, highs, connect=kind != "ablation")
            data.extend({**r, "panel": chr(97 + i), "x_display": x, "display_metric": metric}
                        for r, x in zip(records, xs, strict=True))
        limits(ax, selected)
        if kind == "ablation":
            ax.set_xlim(-0.45, 3.45)
            ax.set_xticks([])
        else:
            ticks = (25, 50, 75, 100) if kind == "minority_retention" else (0, 10, 20, 30)
            margin = (ticks[1] - ticks[0]) * 0.14
            ax.set_xlim(ticks[0] - margin, ticks[-1] + margin)
            ax.set_xticks(ticks, [f"{t}%" for t in ticks])
    if kind != "ablation":
        fig.supxlabel("Minority retention" if kind == "minority_retention" else "Numeric scaling",
                      y=0.173, fontsize=8)
    legend(fig, models)
    return fig, data


def trajectory_figure(rows):
    fig, axes = canvas(1, 3, 2.76, left=0.100, bottom=0.33, wspace=0.49)
    fig.subplots_adjust(top=0.773)
    data = []
    models = ("group_dro", "irm_dro")
    for i, (ax, metric) in enumerate(zip(axes, ("record_risk_mean", "worst_record_risk", "q_next_max"), strict=True)):
        selected = [r for r in rows if r["stage"] == "A" and r["metric"] == metric]
        format_panel(ax, TITLE[metric], i)
        for m in models:
            records = sorted([r for r in selected if r["model"] == m], key=lambda r: int(r["epoch"]))
            xs = [int(r["epoch"]) for r in records]
            require(xs == list(range(1, 9)), m)
            plot_error(ax, m, xs, *([float(r[f]) for r in records] for f in ("mean", "ci_low", "ci_high")),
                       connect=True, markersize=3.4)
            data.extend({**r, "training_rows": 125973} for r in records)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_xlim(0.75, 8.25)
        ax.set_xticks([1, 2, 4, 6, 8])
        ax.set_xlabel("Outer round")
        limits(ax, selected)
    fig.text(0.5, 0.958, "Full NSL-KDD source training (experiment A)", ha="center", va="top", fontsize=8)
    legend(fig, models)
    return fig, data


def risk_figure(rows):
    selected = [r for r in rows if r["stage"] == "A" and r["metric"] == "record_risk"]
    supports = {r["group_name"]: int(r["support"]) for r in selected}
    groups = sorted(supports)
    require(len(groups) == 13 and sum(supports.values()) == 22544, supports)
    fig, axes = canvas(1, 1, 4.25, left=0.225, bottom=0.245)
    ax = axes[0]
    ax.set_title("Official test proxy groups and support", pad=9)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DFE4E8", linewidth=0.5)
    plot_model_points(ax, selected, group_labels=("group_name", groups,
                       [f"{g.replace('|', ' / ')} ({supports[g]:,})" for g in groups], True))
    ax.set_xlim(-0.32, max(float(r["ci_high"]) for r in selected) * 1.05)
    ax.set_xticks([0, 3, 6, 9, 12, 15])
    ax.set_xlabel("Recorded class-weighted cross-entropy")
    legend(fig, MAIN_MODELS)
    return fig, selected


def seed_figure(values, stats):
    fig, axes = canvas(2, 2, 3.62, left=0.105, bottom=0.225, hspace=0.50, wspace=0.36)
    seeds = [42, 21, 87, 123, 2026]
    data = []
    for i, (ax, metric) in enumerate(zip(axes, ("accuracy", "macro_f1", "u2r_recall", "alarm_fpr"), strict=True)):
        means = [r for r in stats if r["metric"] == metric]
        raw = [r for r in values if r["scope"] == "overall" and r["metric"] == metric]
        format_panel(ax, TITLE[metric], i)
        for m, offset in zip(MAIN_MODELS, (-0.15, 0.0, 0.15), strict=True):
            rs = {int(r["seed"]): r for r in raw if r["model"] == m}
            require(set(rs) == set(seeds), rs)
            color, marker, _ = STYLE[m]
            xs = np.arange(5) + offset
            ax.plot(xs, [float(rs[s]["value"]) for s in seeds], color=color, marker=marker, ls="none", ms=3.5)
            data.extend({**rs[s], "kind": "seed", "panel": chr(97 + i), "x_display": x}
                        for s, x in zip(seeds, xs, strict=True))
            r = next(r for r in means if r["model"] == m)
            x = 5.8 + offset
            plot_error(ax, m, [x], [float(r["mean"])], [float(r["ci_low"])], [float(r["ci_high"])],
                       markersize=3.5)
            data.append({**r, "kind": "mean_interval", "panel": chr(97 + i), "x_display": x})
        extensions = means + [{"ci_low": r["value"], "ci_high": r["value"]} for r in raw]
        limits(ax, extensions)
        ax.axvline(4.85, lw=0.6, color="#B6BBC1")
        ax.set_xlim(-0.40, 6.30)
        ax.set_xticks([0, 1, 2, 3, 4, 5.8], [*map(str, seeds), "Mean"])
    legend(fig, MAIN_MODELS, "Seed values and mean with 95% t interval")
    return fig, data
