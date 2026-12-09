# Frozen APTOS development folds and test set

Use `aptos_cv67.csv` for new runs across all architectures. It contains all **3,662 labelled images**
from [Diabetic Retinopathy 224x224 (2019 Data), version 4](https://www.kaggle.com/datasets/sovitrath/diabetic-retinopathy-224x224-2019-data/versions/4),
uploaded by Sovit Ranjan Rath and derived from the
[APTOS 2019 competition](https://www.kaggle.com/competitions/aptos2019-blindness-detection).
This is a resized derivative; full-resolution data and the unlabelled competition
test set are outside this protocol.

## Development folds (seed 67)

The original training and validation images form the **3,113-image development
set**. The original **549-image test set** stays held out because pilot runs
already used development images for training or validation. Sort development
rows by image ID and use `StratifiedGroupKFold(n_splits=5, shuffle=True,
random_state=67)` with the audited duplicate group IDs.

| Partition | Grade 0 | Grade 1 | Grade 2 | Grade 3 | Grade 4 | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 307 | 63 | 170 | 33 | 50 | 623 |
| B | 306 | 63 | 170 | 33 | 51 | 623 |
| C | 307 | 63 | 170 | 33 | 50 | 623 |
| D | 307 | 63 | 169 | 33 | 50 | 622 |
| E | 307 | 63 | 170 | 32 | 50 | 622 |
| Test | 271 | 55 | 150 | 29 | 44 | 549 |

The `split` column contains `A`–`E` or `test`. In a training run, `--fold`
selects the validation fold and the other four become training data. The same
images remain assigned to `test` for every run. Labels, paths and duplicate
groups come from the v1 audit. The [fold metadata](aptos_cv67.metadata.json)
records the method, source audit and manifest checksums, and class counts.

The historical audit artifacts are in the coursework development repository.
To regenerate the fold assignments from the audit, put the original audit CSV
and its metadata in the same directory, then pass the audit path to
`src.data.prepare_cv --audit`.

## Duplicate grouping and limitations

The original audit grouped exact and accepted near-duplicate images before
partitioning. There were 131 multi-image groups, including 37 with conflicting
source labels. The current split preserves the original labels and keeps every
audited group together. Patient identifiers were unavailable, so patient-level
independence could not be verified.

## Download and use

From the project root, install the optional preparation tools:

```bash
uv sync --locked --group data
```

For a fresh download, pin version 4 with KaggleHub (the destination must not
already contain a manually extracted copy):

```bash
uv run --locked --group data python -c 'import kagglehub; print(kagglehub.dataset_download("sovitrath/diabetic-retinopathy-224x224-2019-data/versions/4", output_dir="data/aptos224-v4"))'
```

Place the version-4 images under `data/aptos224-v4/` or provide their directory
at runtime. Images and the cached archive are ignored by Git. In a Kaggle notebook, attach
the same dataset version and use its mounted root instead; do not upload copies
of the images just to share the manifest.

```bash
uv run --locked python -m src.data --config configs/data.yaml --image-root data/aptos224-v4 --fold A
```

The derivative uploader states CC0 on its data card. That label is recorded as
source metadata alongside the [original competition rules](https://www.kaggle.com/competitions/aptos2019-blindness-detection/rules);
the project does not redistribute the image files.
