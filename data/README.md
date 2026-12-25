# Inputs and split definitions

Obtain the datasets from their providers under their respective terms. The repository includes mappings, schema definitions, checksums and a split-membership index. Raw traffic records are distributed by the data providers.

| Directory | Required files | Rows |
| --- | --- | --- |
| `data/nsl/` | `KDDTrain+.txt`, `KDDTest+.txt` | 125,973 / 22,544 |
| `data/unsw/` | `UNSW_NB15_training-set.csv`, `UNSW_NB15_testing-set.csv` | 175,341 / 82,332 |
| `data/netflow/` | `NF-UNSW-NB15-v2.csv`, `NF-CSE-CIC-IDS2018-v2.csv` | 2,390,275 / 18,893,708 |

**NSL-KDD.** See the [UNB dataset page](https://www.unb.ca/cic/datasets/nsl.html) and the [input mirror and taxonomy notes](nsl/DATA_SOURCE.md). The [mapping](nsl/label_mapping.csv) assigns httptunnel to R2L and worm to DoS. The test set contains 2,885 R2L and 67 U2R records. The two input files are headerless. The label and difficulty columns are excluded from the predictors.

**UNSW-NB15.** See the [provider](https://research.unsw.edu.au/projects/unsw-nb15-dataset) and the [CSV mirror used for the experiment](https://huggingface.co/datasets/Mouwiya/UNSW-NB15-small). Preserve the predefined training and testing files. The original ID, attack category and binary label are excluded from the predictors. The [overlap index](unsw/seen_test_ids.csv) contains 8,541 released test IDs whose input signatures were also present in training. Excluding these IDs gives the 73,791-row diagnostic view. The primary test view includes all 82,332 records.

**NetFlow v2.** Download the named v2 datasets from the [University of Queensland collection](https://staff.itee.uq.edu.au/marius/NIDS_datasets/) and extract the CSV files. Use the shared fields listed in [schemas.json](../schemas.json). The source fit supplies all scaling and categorical vocabularies. The diagnostic view excludes target vectors that occur among the source inputs after transformation to float32, leaving 18,875,247 target rows.

The [reference digests](../checksums.json) apply to the uncompressed files. Changing line endings, reordering rows, or resaving a CSV in a spreadsheet application changes its digest.
