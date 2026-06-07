# Enhancing Predictive Gait Simulations Through Optimized Pose Priors

Bachelor Thesis — Xiang Wang, Friedrich-Alexander University Erlangen-Nuremberg, 2026

---

## Structure

```
bt-xiang-wang/
├── latex/                        # Thesis LaTeX source (compile-ready)
│   ├── Bilder/                   # Figures used in the thesis
│   ├── asm_vorlage.tex           # Main LaTeX entry point
│   └── ...                       # Chapter and section source files
├── evaluation/
│   ├── auto_evaluate.py          # Generates EvaluationResults.xlsx with metrics and plots
│   └── *.mat                     # Reference data (Winter, Fukuchi, Falisse2019)
├── main/
│   ├── src/
│   │   ├── vaemodel.py               # M1 — baseline MSE-VAE, MATLAB interface
│   │   ├── vaemodel_sf_A.py          # M2 — group-level data-driven scaling
│   │   ├── vaemodel_sf_B.py          # M3 — group inverse-RMS with q-anchor (best)
│   │   ├── vaemodel_sf_C.py          # M4 — per-feature inverse-std scaling
│   │   ├── vaemodel_nll.py           # M5 — heteroscedastic NLL-VAE
│   │   ├── vaetrainer.py             # Training script (MSE loss)
│   │   ├── vaetrainer_nll.py         # Training script (heteroscedastic NLL loss)
│   │   └── data/
│   │       └── addBiomechanicsDataset.py  # Dataset loader
│   ├── scripts/
│   │   ├── script3D.m                # Main OCP entry point (calls standing3D + running3D)
│   │   ├── standing3D.m              # Standing OCP — provides initial guess for running
│   │   ├── running3D.m               # Running/walking OCP problem definition
│   │   ├── run_from_config.m         # Batch runner (reads configs/run_config.json)
│   │   ├── compute_invrms_weights.py # Pre-compute inverse-RMS weights for M2/M3
│   │   ├── generate_heatmap.py       # Joint Score heatmap (Figure 3.1)
│   │   ├── generate_stick_figures.py # Sagittal stick-figure plots (Figures 3.5–3.7)
│   │   ├── extract_walking_GRF.m     # Extract Winter walking GRF reference
│   │   └── extract_running_GRF.m     # Extract Fukuchi running GRF reference
│   ├── configs/
│   │   ├── vaetrainer.yaml           # VAE training hyperparameters
│   │   └── run_config.json           # OCP batch configuration (all 40 cells)
│   └── vaeReconstructionTerm.m       # MATLAB cost term — copy into BioMAC-Sim-Toolbox
└── README.md
```

Model checkpoints are **not included** (≈346 MB). Train from scratch as described below.

---

## Prerequisites

### Python (VAE training and analysis)

Python ≥ 3.12. Install with [uv](https://github.com/astral-sh/uv) or pip:

```bash
cd main
uv sync          # preferred
# or
pip install torch numpy scikit-learn matplotlib pyyaml nimblephysics tqdm
```

### MATLAB (OCP simulation)

- MATLAB R2023a or later with IPOPT solver
- [BioMAC-Sim-Toolbox](https://github.com/mad-lab-fau/BioMAC-Sim-Toolbox) — clone into the repo root:
  ```bash
  git clone https://github.com/mad-lab-fau/BioMAC-Sim-Toolbox
  ```
- Copy `main/vaeReconstructionTerm.m` into:
  `BioMAC-Sim-Toolbox/src/problem/@Collocation/`

---

## Reproducing the Results

### Step 1 — Download the AddBiomechanics dataset

Download the processed parquet files from [addbiomechanics.org](https://addbiomechanics.org) and set the path in `main/configs/vaetrainer.yaml`.

### Step 2 — Train VAE models

The experiment uses 8 input configurations × 2 loss types. Edit `main/configs/vaetrainer.yaml` to set `input_type` (e.g. `q_qdot_M`) and `loss` (`mse` or `nll`), then run from `main/`:

```bash
cd main
python -m src.vaetrainer       # MSE-VAE  → result/model/<input_type>/
python -m src.vaetrainer_nll   # NLL-VAE  → result/model_nll/<input_type>/
```

Repeat for all 8 input configurations: `q`, `q_qdot`, `q_M`, `q_M_ankle`, `q_qdot_M`, `q_qdot_M_ankle`, `F`, `q_dot_F`.

### Step 3 — Compute inverse-RMS weights (required for M2 and M3)

After training, run once per model checkpoint:

```bash
python main/scripts/compute_invrms_weights.py \
    --checkpoint main/result/model/<input_type>/BiomechPriorVAE_best_27.pth \
    --scaler     main/result/model/<input_type>/scaler_27.pkl
```

This writes `invrms_27.pkl` next to the checkpoint, which `vaemodel_sf_B.py` loads at inference time.

### Step 4 — Run the OCP batch (40 cells)

Edit `main/configs/run_config.json` to point each entry at the correct checkpoint folder and set `pymodule` to one of `vaemodel`, `vaemodel_sf_A`, `vaemodel_sf_B`, `vaemodel_sf_C`, `vaemodel_nll`. Then in MATLAB:

```matlab
cd main/scripts
run_from_config
```

Results are saved under `OCPresults/IntroductionExamples/<folder>__<pymodule>/<input_type>/`.

### Step 5 — Evaluate results

```bash
python evaluation/auto_evaluate.py
```

This reads simulation outputs from `SimResult_Extraction/`, compares them against the bundled reference data (Winter, Fukuchi, Falisse2019), and writes `evaluation/eval_results/EvaluationResults.xlsx` with per-joint MAE, Pearson R, and GRF plots for all strategies and input configurations.

### Step 6 — Generate thesis figures

```bash
python main/scripts/generate_heatmap.py       # Joint Score heatmap (Figure 3.1)
python main/scripts/generate_stick_figures.py # Stick figures (Figures 3.5–3.7, Appendix A)
```

Reference GRF data (Winter walking, Fukuchi running) can be extracted with:

```matlab
extract_walking_GRF
extract_running_GRF
```

---

## Compile the Thesis

```bash
cd latex
pdflatex asm_vorlage
bibtex asm_vorlage
pdflatex asm_vorlage
pdflatex asm_vorlage
```

---

## DOF note

The AddBiomechanics dataset uses the Rajagopal model (37 DOFs); the OCP uses `gait3d_pelvis213` (33 DOFs). The four wrist DOFs absent from the OCP are automatically zero-padded inside each `vaemodel*.py` before inference.
