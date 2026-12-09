# Diabetic retinopathy classification

BMDS2114 Machine Learning coursework. Four pipelines predict diabetic retinopathy grades 0–4 from retinal fundus images. The evaluation reports quadratic weighted kappa (QWK), macro F1, accuracy, per-grade performance, and single-image inference latency.

## Data and setup

Use the [APTOS 224 × 224 derivative, version 4](https://www.kaggle.com/datasets/sovitrath/diabetic-retinopathy-224x224-2019-data/versions/4). Extract it to `data/aptos224-v4` or pass the path to the directory containing `colored_images/` and `train.csv`. The [frozen split](splits/README.md) defines five development folds with 3,113 images in total and a held-out partition of 549 images.

```bash
uv sync --locked --no-sources
```

The project uses Python 3.12. The optional EDA and augmentation notebooks also use a Jupyter kernel and Matplotlib.

## Training

| Pipeline | Owner | Scratch baseline | Selected recipe |
| --- | --- | --- | --- |
| MobileNetV3-Small | Jing Yu | `mobilenet_v3_small_scratch.yaml` | `mobilenet_v3_small_lr7e-4_320px.yaml` |
| ResNet-18 | Xiaobing | `resnet18_scratch.yaml` | `resnet18_sqrt_expected_grade.yaml` |
| EfficientNet-B0 | Isaac | `efficientnet_b0_scratch.yaml` | `efficientnet_b0_dropout_040_lr_001.yaml` |
| DeiT-Tiny | Shi Wei | `deit_tiny_scratch.yaml` | `deit_tiny_corn.yaml` |

All recipes are in `configs/experiments/`. Cross-validation selects each fold's checkpoint by validation QWK and reports the mean across the five folds. Choose `cpu`, `mps`, or `cuda` for your machine.

```bash
WANDB_MODE=offline uv run --locked --no-sources python -m src.cross_validate \
  --config configs/experiments/resnet18_sqrt_expected_grade.yaml \
  --image-root data/aptos224-v4 \
  --output-dir outputs/resnet18-cv \
  --device cpu
```

For a full development refit, run `python -m src.refit` with the selected cross-validation directory, split manifest, image root, and a fresh output directory. For online experiment tracking, sign in to W&B and configure your own project. Historical Kaggle and Colab notebooks preserve the original experiment settings and source references.

## Final weights and evaluation

[Download the four final fitted checkpoints from Google Drive](https://drive.google.com/file/d/1XpFqnS9alnaySb_5PcJo-INvJnomCaWa/view?usp=drivesdk). Extract the ZIP to `checkpoints/retinopathy-s67`. The extracted directory should contain `protocol.json` and a subdirectory for each model with `final.pt` and `run.json`. The SHA-256 of the ZIP is `53566067a8d503f60c1d7f0038086c9dc72f54d069cd475a4c9f3893bf4304a4`.

```bash
WANDB_MODE=offline uv run --locked --no-sources python -m src.final_evaluation \
  --refit-dir checkpoints/retinopathy-s67 \
  --image-root data/aptos224-v4 \
  --output-dir outputs/held-out-reproduction \
  --device cpu --hardware 'Local CPU'
```

The bundle contains the 320 × 320 MobileNetV3-Small follow-up refit and the original ResNet-18, EfficientNet-B0, and DeiT-Tiny refits. The evaluator uses the saved input resolution and decoder for each model. The two-model ensemble averages ResNet-18 and EfficientNet-B0 probabilities. The four-model ensemble also includes DeiT-Tiny and the bundled MobileNetV3-Small.

`results/phase4-held-out-s67/` records the original held-out evaluation, whose MobileNetV3-Small and four-model ensemble used the earlier 224 × 224 CORN refit. `results/phase4-followup-mobilenet-test-s67/` contains the 320 × 320 follow-up results. `results/phase4-posthoc-deit-expected-grade-s67/` records the later decoder analysis of the saved DeiT-Tiny probabilities. The bundled DeiT-Tiny run uses the argmax rule recorded for the original held-out evaluation.
