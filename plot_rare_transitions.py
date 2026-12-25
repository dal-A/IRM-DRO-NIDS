"""Plot paired prediction destinations from the five NSL-KDD seed tables."""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=here / "results/nsl_rare_transitions.csv")
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    (args.out / "figures").mkdir(exist_ok=True, parents=True)
    data = pd.read_csv(args.data)
    order = ["correct_family", "other_attack", "normal"]
    rows = pd.MultiIndex.from_product([["R2L", "U2R"], order])
    keys = ["true_class", "group_dro", "irm_dro"]
    assert not data.duplicated(keys + ["seed"]).any()
    assert set(data.seed) == {42, 21, 87, 123, 2026}
    assert (data.groupby(keys).size() == 5).all()
    counts = data.groupby(keys)["count"].mean().unstack().reindex(index=rows, columns=order)
    assert np.allclose(counts.to_numpy().reshape(2, 3, 3).sum(axis=(1, 2)), [2885, 67])
    fractions = counts.div(counts.sum(axis=1), axis=0).to_numpy()
    plt.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none", "font.size": 10,
                         "font.sans-serif": ["DejaVu Sans"]})
    names = ["Correct family", "Other attack", "Normal"]
    fig, ax = plt.subplots(figsize=(5.85, 3.65))
    ax.imshow(fractions, cmap="Blues", vmin=0, vmax=1, aspect="auto", interpolation="none")
    ax.set_xticks(range(3), names)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Prediction with IRM+DRO", labelpad=8)
    ax.set_yticks(range(6), [f"{family}   {name}" for family in ["R2L", "U2R"] for name in names])
    ax.set_ylabel("True family and Group-DRO prediction")
    for (r, c), value in np.ndenumerate(counts.to_numpy()):
        ax.text(c, r, f"{value:,.1f}", ha="center", va="center",
                color="white" if fractions[r, c] > 0.58 else "#142332")
    ax.axhline(2.5, color="white", linewidth=3)
    ax.tick_params(length=0, pad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.subplots_adjust(left=.36, right=.985, top=.80, bottom=.035)
    fig.savefig(args.out / "figures/rare_transitions.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
