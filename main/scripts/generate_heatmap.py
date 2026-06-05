"""
Regenerate joint_score_heatmap.pdf from EvaluationResults.xlsx (Leaderboard sheet).
All 40 (strategy, input-config) cells are shown; cells with sub-optimal IPOPT
termination (R=Restoration, X=Max-iter) are annotated with a dagger symbol.
"""

import openpyxl
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap

EXCEL = "evaluation/eval_results/EvaluationResults.xlsx"
OUT_PDF = "these-latex-template-main/Bilder/results/joint_score_heatmap.pdf"
OUT_PNG = "these-latex-template-main/Bilder/results/joint_score_heatmap.png"

MODEL_MAP = {
    "model_epoch100__vaemodel":       "M1",
    "model_epoch100__vaemodel_sf_A":  "M2",
    "model_epoch100__vaemodel_sf_B":  "M3",
    "model_epoch100__vaemodel_sf_C":  "M4",
    "model_nll__vaemodel_nll":        "M5",
}
MODEL_ORDER = ["M1", "M2", "M3", "M4", "M5"]
MODEL_LABELS = {
    "M1": "M1 (vaemodel)",
    "M2": "M2 (sf_A)",
    "M3": "M3 (sf_B)",
    "M4": "M4 (sf_C)",
    "M5": "M5 (nll)",
}

CFG_ORDER = ["q", "q_qdot", "q_M", "q_M_ankle", "q_qdot_M", "q_qdot_M_ankle", "F", "q_dot_F"]
CFG_LABELS = {
    "q":             "q",
    "q_qdot":        "q_qdot",
    "q_M":           "q_M",
    "q_M_ankle":     "q_M_ankle",
    "q_qdot_M":      "q_qdot_M",
    "q_qdot_M_ankle":"q_qdot_M_ankle",
    "F":             "F",
    "q_dot_F":       "q_dot_F",
}

# IPOPT convergence status from thesis Table 3.1 (results chapter)
# O=Optimal, A=Acceptable, R=RestorationFailed, X=MaxIter
CONVERGENCE = {
    "M1": {"q":"O","q_qdot":"O","q_M":"O","q_M_ankle":"O","q_qdot_M":"O","q_qdot_M_ankle":"O","F":"R","q_dot_F":"O"},
    "M2": {"q":"O","q_qdot":"O","q_M":"O","q_M_ankle":"O","q_qdot_M":"O","q_qdot_M_ankle":"O","F":"O","q_dot_F":"O"},
    "M3": {"q":"O","q_qdot":"O","q_M":"O","q_M_ankle":"O","q_qdot_M":"O","q_qdot_M_ankle":"O","F":"O","q_dot_F":"O"},
    "M4": {"q":"O","q_qdot":"O","q_M":"X","q_M_ankle":"O","q_qdot_M":"R","q_qdot_M_ankle":"O","F":"O","q_dot_F":"O"},
    "M5": {"q":"R","q_qdot":"O","q_M":"O","q_M_ankle":"O","q_qdot_M":"R","q_qdot_M_ankle":"O","F":"X","q_dot_F":"R"},
}

# Load Excel
wb = openpyxl.load_workbook(EXCEL)
ws = wb["Leaderboard"]

# Parse leaderboard: columns B=Model, C=Type, W=JointScore (1-indexed: col 2, 3, 23)
scores = {}
for row in ws.iter_rows(min_row=9, values_only=True):  # data starts at row 9
    if row[0] is None:
        continue
    model_raw = row[1]   # col B
    cfg_raw   = row[2]   # col C
    score     = row[22]  # col W (index 22 = col 23)
    if model_raw in MODEL_MAP and cfg_raw in CFG_ORDER and score is not None:
        m = MODEL_MAP[model_raw]
        scores[(m, cfg_raw)] = float(score)

# Build matrix (rows=models, cols=configs)
data = np.full((5, 8), np.nan)
for i, m in enumerate(MODEL_ORDER):
    for j, c in enumerate(CFG_ORDER):
        if (m, c) in scores:
            data[i, j] = scores[(m, c)]

print("Loaded scores:")
for i, m in enumerate(MODEL_ORDER):
    for j, c in enumerate(CFG_ORDER):
        v = data[i, j]
        print(f"  {m} / {c}: {v:.3f}" if not np.isnan(v) else f"  {m} / {c}: NaN")

# Best cell
best_i, best_j = np.unravel_index(np.nanargmin(data), data.shape)
print(f"Best cell: {MODEL_ORDER[best_i]} / {CFG_ORDER[best_j]} = {data[best_i,best_j]:.3f}")

# Colormap: green (good/low) → white → red (bad/high)
cmap = LinearSegmentedColormap.from_list(
    "rg", [(0.0, "#1a7a1a"), (0.35, "#a8d5a2"), (0.5, "#ffffff"), (0.7, "#f4a460"), (1.0, "#8b0000")]
)
VMIN, VMAX = 3.0, 16.0

# Plot
plt.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "font.size": 9,
    "axes.linewidth": 0.8,
})

fig, ax = plt.subplots(figsize=(11, 3.5))
im = ax.imshow(data, cmap=cmap, vmin=VMIN, vmax=VMAX, aspect="auto")

# Colourbar
cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cbar.set_label(r"Joint Score (°)", fontsize=9)

# Axis ticks
ax.set_xticks(range(8))
ax.set_xticklabels([CFG_LABELS[c] for c in CFG_ORDER], rotation=30, ha="right", fontsize=8)
ax.set_yticks(range(5))
ax.set_yticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], fontsize=8)

# Cell text
for i in range(5):
    for j in range(8):
        v = data[i, j]
        conv = CONVERGENCE[MODEL_ORDER[i]][CFG_ORDER[j]]
        if np.isnan(v):
            txt = "--"
            col = "black"
        else:
            dagger = "*" if conv in ("R", "X") else ""
            txt = f"{v:.1f}{dagger}"
            # choose dark/light text based on bg
            norm_v = (v - VMIN) / (VMAX - VMIN)
            col = "white" if norm_v < 0.15 or norm_v > 0.85 else "black"
        ax.text(j, i, txt, ha="center", va="center", fontsize=7.5, color=col)

# Highlight best cell
rect = mpatches.FancyBboxPatch(
    (best_j - 0.48, best_i - 0.48), 0.96, 0.96,
    boxstyle="square,pad=0.0", linewidth=2.2,
    edgecolor="#0055cc", facecolor="none"
)
ax.add_patch(rect)

NOVAE_JS = 13.74  # no-VAE baseline Joint Score
# Mark no-VAE baseline on the colorbar with a dashed tick
novae_norm = (NOVAE_JS - VMIN) / (VMAX - VMIN)
cbar.ax.axhline(novae_norm, color="black", lw=1.0, ls="--")
cbar.ax.text(2.6, novae_norm, f"noVAE\n{NOVAE_JS}°",
             transform=cbar.ax.transData, fontsize=7, va="center", ha="left",
             color="black")

ax.set_title(
    "Joint Score heatmap — lower is better; * = sub-optimal IPOPT convergence (R/X); "
    "best cell outlined in blue; dashed colorbar tick = no-VAE baseline (13.74°)",
    fontsize=8, pad=6
)

plt.tight_layout()
fig.savefig(OUT_PDF, bbox_inches="tight", dpi=200)
fig.savefig(OUT_PNG, bbox_inches="tight", dpi=200)
print(f"Saved {OUT_PDF}")
print(f"Saved {OUT_PNG}")
