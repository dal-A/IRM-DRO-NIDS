"""Render the nine figures in manuscript order using the supplied numerical results."""
import argparse
from pathlib import Path
import subprocess
import sys
import plot_main as plots

HERE = Path(__file__).resolve().parent


def render(out):
    results = HERE / "results"
    out.mkdir(parents=True, exist_ok=True)
    plots.set_style()
    jobs = [
        ("f01_main_models", plots.main_figure, ["main_results"]),
        ("f02_class_prf", plots.class_figure, ["per_class"]),
        ("f08_seed_variation", plots.seed_figure, ["A_per_seed_metrics", "seed_intervals"]),
        ("f03_minority_retention", lambda r: plots.score_figure(r, "minority_retention"), ["retention_results"]),
        ("f04_numeric_scaling", lambda r: plots.score_figure(r, "numeric_shift"), ["numeric_shift"]),
        ("f06_dro_trajectory", plots.trajectory_figure, ["training_trajectory"]),
        ("f07_test_group_risk", plots.risk_figure, ["group_risk"]),
    ]
    for name, make, sources in jobs:
        fig, _ = make(*(plots.csv_rows(results / (s + ".csv")) for s in sources))
        fig.savefig(out / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
        plots.plt.close(fig)
    for script, data in [("plot_netflow.py", "netflow_threshold_grid.csv.gz"),
                         ("plot_rare_transitions.py", "nsl_rare_transitions.csv")]:
        subprocess.run([sys.executable, str(HERE / script), "--data", str(results / data),
                        "--out", str(out.parent)], check=True)
    print("Wrote nine PDF figures to", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    render(parser.parse_args().out / "figures")
