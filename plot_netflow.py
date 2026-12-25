"""Plot the mean target recall and benign FPR at each score threshold."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    (args.out / "figures").mkdir(exist_ok=True, parents=True)
    data = pd.read_csv(args.data)
    mean = data.groupby(["model", "threshold"], as_index=False)[["alarm_fpr", "attack_recall"]].mean()
    styles = (
        ("balanced_logistic", "Balanced logistic", "#555555", ":", "s"),
        ("group_dro", "Group-DRO", "#145582", "-", "o"),
        ("irm_dro", "IRM+DRO", "#a04516", "--", "^"),
    )
    matplotlib.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42, "svg.fonttype": "none",
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, ax = plt.subplots(figsize=(5.65, 3.85), layout="constrained")
    for key, en, color, linestyle, marker in styles:
        points = mean.loc[mean.model == key].sort_values("threshold", ascending=False)
        ref = points.loc[points.threshold == 0.5].iloc[0]
        ax.plot(points.alarm_fpr, points.attack_recall, color=color, ls=linestyle,
                lw=1.65, label=en)
        ax.plot(ref.alarm_fpr, ref.attack_recall, marker=marker, color=color,
                ls="none", ms=6, markeredgecolor="white", markeredgewidth=0.6)
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xticks=[0, .2, .4, .6, .8, 1],
           yticks=[0, .2, .4, .6, .8, 1])
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Benign-flow false-alarm rate")
    ax.set_ylabel("Attack recall")
    ax.grid(axis="y", color="#dedede", lw=0.5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False)
    target = args.out / "figures" / "netflow_alert_thresholds.pdf"
    fig.savefig(target, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
