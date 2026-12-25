# IRM-DRO-NIDS

Research code for **Rare Attack Recognition and Benign False Alarms in Imbalanced Network Intrusion Detection**.

The experiments ask how gradient alignment and adaptive group weighting affect rare attack recognition and false alarms on benign traffic. The repository contains the linear classifiers, data transformations, evaluation and plotting code, and the numerical results used in the paper. The public entry points use relative paths and the same optimizer kernels as the paper runs.

## Check the results without training

Use Python 3.12 (reference version 3.12.4). From the repository root, create and activate a virtual environment, then run

```bash
python -m pip install -r requirements.txt
python verify.py
python figures.py
```

The verifier recomputes 1,116 five-seed summaries from the supplied observations, checks both margins of the paired transition matrices, and compares 15 NetFlow curves at the default decision threshold with the full-target metrics. The plotting command reads [results](results/) and writes nine PDFs to `outputs/figures/`. No external data files are required for these commands.

## Reproduce the experiments

Download the inputs from the [data sources](data/README.md) and keep their original bytes. The training driver checks [SHA-256 digests](checksums.json) before processing the data. Each invocation needs a new output directory. Use `--data PATH` to point to a different directory containing the two files for that experiment.

For a single full-training NSL-KDD run with three additional test-time scaling conditions, use

```bash
python train.py nsl --model irm_dro --seed 42 --retention 1 --out outputs/one-run
```

The reference run correctly classified 17,646 of 22,544 test records and raised 834 false alarms on 9,711 benign records. The macro-F1 was 0.64243548. Floating-point and solver behavior may vary across numerical libraries. Use the pinned scikit-learn version to preserve the multinomial binary baseline.

For the full experiment sets, run each command separately.

```bash
python train.py nsl --out outputs/nsl
python train.py unsw --out outputs/unsw
python train.py netflow --out outputs/netflow
python run_group_experiments.py logo --output-dir outputs/leave-group
```

- **NSL-KDD.** The official training set defines 13 protocol–flag groups. Full training compares balanced logistic regression, uniform softmax, IRM-only, Group-DRO and IRM+DRO. The last four models form a two-by-two comparison of gradient alignment and weight updates. The three main classifiers also use nested 75%, 50% and 25% retention of each rare family. The full-data fits are reused to scale the 38 standardized numerical test columns by 1.1, 1.2 and 1.3, independently. A complete five-seed run writes paired contrasts and prediction transitions through [analysis.py](analysis.py).
- **UNSW-NB15.** The native ten-class experiment uses the predefined train/test split. It evaluates the full test set and a second view restricted to feature signatures absent from training. Both views use the same fitted model.
- **NetFlow transfer.** The binary classifier fits NF-UNSW-NB15-v2 and scores NF-CSE-CIC-IDS2018-v2. The full target and the unseen-input subset share predictions. Training accumulates group statistics in blocks of 50,000 rows before each full-batch update. The target transform uses blocks of 150,000 rows. Plan for at least 30 GB of free disk space for the dense target cache alone, plus the input files and sufficient RAM for the source arrays and solver. The threshold sweep uses the full target.
- **Leave-one-group-out diagnostic.** This separate seed-42 analysis takes a stratified subsample of the official NSL-KDD training file with a nominal size of 30,000. It refits preprocessing within each fold and never reads the official test file. Use the default input location for this command.

## Implementation and results

| Experiment or output | Code | Reference data |
| --- | --- | --- |
| Training and ablations | [Driver](train.py), [softmax and logistic regression](run_experiments.py), [native](learner_native.py) and [streamed](learner_streamed.py) learners | [Five-model metrics](results/nsl_seed_metrics.csv), [paired contrasts](results/nsl_paired_contrasts.csv) |
| Rare-family predictions | [Paired analysis](analysis.py) | [Routes](results/nsl_rare_routing.csv), [transitions](results/nsl_rare_transitions.csv) |
| Retention and scaling | [Sampling and features](inputs.py), [test scaling](shift.py) | [Training membership counts](results/retention_membership.csv), [retention](results/retention_results.csv), [scaling](results/numeric_shift.csv) |
| Group behavior | [Training risks](risk_diagnostics.py), [test risks](risk_views.py) | [Trajectory](results/training_trajectory.csv), [test groups](results/group_risk.csv), [held-out folds](results/leave_group_risks.csv) |
| External evaluation | [Schemas](schemas.json), [metrics](metrics_native.py) | [UNSW-NB15](results/unsw_native.csv), [NetFlow](results/netflow_transfer.csv), [threshold grid](results/netflow_threshold_grid.csv.gz) |
| Figures and uncertainty | [Figures](figures.py), [intervals](verify.py) | [Seed intervals](results/seed_intervals.csv), [recorded computation costs](results/resources.csv) |

The five seeds are 42, 21, 87, 123 and 2026. The softmax learners use eight rounds of 20 full-batch Adam steps. The adaptive update uses a rate of 0.7 and the alignment penalty uses a coefficient of 0.1 when enabled. The logistic baseline uses class balancing, L-BFGS, tolerance 1e-5 and a 5,000-iteration cap. The driver limits numerical thread pools to two.

The results use the following file prefixes. A denotes the official NSL-KDD split, C the retention study, D the numerical scaling study, S30 the native UNSW-NB15 experiment and S31 the NetFlow transfer. Each seed interval uses the sample standard deviation and a two-sided Student t critical value with four degrees of freedom. It describes variation across training runs on fixed data. The benign false-alarm rate is the fraction of benign records classified as any attack. Undefined rates are stored as missing values. The released CSVs preserve the original results, and new runs write to the selected output directory.
