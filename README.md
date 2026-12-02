# SOOP stroke outcome prediction across MRI field strengths

This repository reproduces discharge outcome prediction after acute ischemic
stroke using DWI-TRACE and ADC MRI, IBSI-aligned core and 5-mm perilesional
radiomics with adaptive high-ADC pruning, and frozen DINOv2 ViT-B/14
embeddings. The analysis compares late stacking and gated cross-modal
attention. Development uses 1.5T and evaluation uses a locked 3.0T
intra-institutional scanner-domain holdout within OpenNeuro SOOP.

## Locked benchmarks

The cohort comprises 613 participants across 469 at 1.5T and 144 at 3.0T.
Unfavorable discharge outcome is modified Rankin Scale 3–6.

| Model | 1.5T nested out-of-fold AUC | 3.0T holdout AUC |
| --- | ---: | ---: |
| Late Stack (development-selected primary) | 0.779 | 0.808 |
| Gated Attention (secondary) | 0.756 | 0.827 |
| NIHSS + clinical and lesion geometry | 0.811 | 0.810 |
| NIHSS + geometry + imaging fusion score | 0.793 | 0.800 |

On the 3.0T holdout, adding the imaging fusion score to the NIHSS benchmark
gave a paired ΔAUC of −0.010 (p = 0.696). These are benchmarks from the study
run. Differences in GPU, libraries and Parquet serialization can affect a rerun.
The reference extraction used SciPy 1.17.1. The later 20-permutation analysis
used scikit-learn 1.9.1. The pins below use a single environment based on the
reference modeling run.

## Environment

Use Linux, Python 3.11 and an NVIDIA GPU with a CUDA 12.6-compatible driver.
The reference modeling run used a Tesla T4. The commands below use Bash.
PyRadiomics may require a C/C++ compiler when a wheel is unavailable.
Install the NumPy build dependency before building PyRadiomics.

```bash
uv venv --python 3.11 --seed
source .venv/bin/activate
uv pip install numpy==1.26.4 setuptools==80.9.0 wheel==0.45.1
uv pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.7.1 torchvision==0.22.1
uv pip install --no-build-isolation -r requirements.txt
uv pip install pytest==8.3.5
PYTHONPATH=. python -m pytest
```

With standard pip, create the environment using `python3.11 -m venv .venv`,
activate it as above and substitute `python -m pip` for `uv pip`.

## Reproduce the analysis

Run from the repository root. Obtain `participants.tsv` from the SOOP 1.1.2
snapshot on [OpenNeuro](https://doi.org/10.18112/openneuro.ds004889.v1.1.2)
and save it to `outputs/inputs/participants.tsv`. The manifest builder uses
the public SOOP S3 inventory and scanner sidecars to verify the released
split and reconstruct the full, 620-participant manifest, including the
seven voxel-cap exclusions. It checks the manifest digest and halts if
source metadata or asset sizes have changed. Use `--inventory` to supply
a previously saved inventory from the matching snapshot if needed.

```bash
mkdir -p outputs/inputs
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8 MPLBACKEND=Agg

python -m src.build_soop_manifest
python -m src.extract_soop_features --manifest outputs/inputs/soop_cohort_manifest.csv \
  --output-dir outputs/inputs --device cuda --workers 1 --resume
python -m src.train_eval_models --manifest outputs/inputs/soop_cohort_manifest.csv \
  --images outputs/inputs/soop_image_features.parquet --output-dir outputs/phase3_modeling
python -m src.generate_tables
python -m src.generate_figures
```

The extractor streams scans temporarily and processes the 613 released
participants, skipping the seven documented voxel-cap exclusions. The first run
retrieves pretrained DINOv2 weights. Modeling uses participant-grouped 5×3
nested cross-validation with development-only selection and frozen holdout
thresholds. It writes discrimination, calibration, decision curves, SHAP and
modality-attention outputs under `outputs/phase3_modeling/`. The statistics
script writes tables and runs 20 additional label permutations. The figure
script writes 600 DPI PNGs and vector PDFs. Generated files under `outputs/`
can contain participant outcomes and should stay local.

## Data and license

The supplied CSV files contain public OpenNeuro participant IDs and scanner
allocation or voxel-cap records. Obtain source imaging and clinical metadata
from the [SOOP dataset](https://openneuro.org/datasets/ds004889/versions/1.1.2).
This repository redistributes no source scans, clinical tables or fitted models.
The code is available under the MIT License. Dataset and pretrained weights
retain their respective upstream terms.
