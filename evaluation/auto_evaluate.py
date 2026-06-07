#!/usr/bin/env python3
"""Auto-evaluate biomechanical simulation results from SimPathAutoTest.xlsx.

Methodology notes (read this before interpreting plots):
  * Sim joint trajectories are stored as (nJoints, N) for one half gait cycle
    (N=50 in script3D.m, sym=1). For each joint we form a full right-leg cycle
    by hstack(R-half, L-half) which works because periodicity+symmetry forces
    L = R phase-shifted by 50% (verified on the data).
  * References:
      - Running: HGC-averaged Fukuchi data (IK_average_running_HGC.mat) at
        100 samples (1% steps). Population std is not stored consistently
        with this mean, so the displayed band has zero width.
      - Walking joints: Winter mean/std (50 samples, 2% steps) upsampled to
        100 samples by linear interpolation.
      - Walking GRF: Winter Fy/Fx mean+std (50 samples) + Falisse2019.
      - All curves are circularly phase-shifted to maximise FFT cross
        correlation with the reference's hip flexion (joint-level shift
        is propagated, mirroring how a single gait cycle aligns).
  * IMPORTANT: Pearson R reported below is computed AFTER FFT phase
    alignment, so it is upward-biased relative to studies that align by
    heel-strike events. We additionally report an UNALIGNED RMSE so the
    bias is visible.
  * Falisse2019 is read at one fixed walking and one fixed running speed
    (FALISSE_WALK_SPEED / FALISSE_RUN_SPEED below). If your simulation runs
    at a different speed, change those constants. Available keys:
    'Speed_073' to 'Speed_273' in 0.1 m/s increments.
  * The noVAE baseline is a single hard-coded run; treat it as one sample,
    not a population.
"""

import os
import sys
import shutil
import subprocess
import numpy as np
import scipy.io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import openpyxl
from openpyxl.drawing.image import Image as XlImage
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.utils import get_column_letter
from io import BytesIO
from tempfile import NamedTemporaryFile
from collections import defaultdict

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(EVAL_DIR)

# ── User-tunable evaluation settings ──
# Falisse2019 reference speeds. Available: 'Speed_073' … 'Speed_273'.
FALISSE_RUN_SPEED  = 'Speed_273'  # 2.73 m/s
FALISSE_WALK_SPEED = 'Speed_133'  # 1.33 m/s
# If True, recentre Falisse on the reference mean per joint (legacy behaviour,
# strictly speaking unfair to VAE/noVAE which receive no such correction).
NORMALISE_FALISSE_MEAN = False

# ── Output directory ──
# All results (EvaluationResults.xlsx + PNG plots) are written here.
# The folder is created on each run; existing files with the same name are
# overwritten so old runs do NOT accumulate.  Change this path as needed.
OUTPUT_DIR = os.path.join(EVAL_DIR, 'eval_results')

# ── Joint indices ──
joint_indices = {
    "hip_flexion_r": 6, "knee_angle_r": 9, "ankle_angle_r": 10,
    "hip_flexion_l": 13, "knee_angle_l": 16, "ankle_angle_l": 17,
}
joint_indices_falisse = {"hip_flexion": 9, "knee_angle": 13, "ankle_angle": 15}

# ── Method directories: edit here to add/remove methods ──
# Each entry maps a "model_group" label (used everywhere downstream and as the
# row label in EvaluationResults.xlsx) to its BASE directory under SimResult_Extraction.
#
# ── STRICT split-directory convention ──
# Results MUST be stored in SEPARATE directories using the `_run` / `_walk` suffix:
#   Running results → SimResult_Extraction/{model}_run/{type}/
#   Walking results → SimResult_Extraction/{model}_walk/{type}/
# The script ONLY looks for these split directories; the base directory is NOT used.
# If neither _run nor _walk exists for a model, that model is skipped.
#
# Example: for "model_epoch100__vaemodel_sf_A" the script expects:
#   SimResult_Extraction/model_epoch100__vaemodel_sf_A_run/   ← run sims
#   SimResult_Extraction/model_epoch100__vaemodel_sf_A_walk/  ← walk sims
# Each contains type subdirs (q, q_qdot, q_M, ...) with .mat files.
REPO_ROOT_FOR_METHODS = os.path.dirname(EVAL_DIR)
METHOD_DIRS = {
    "model_epoch100__vaemodel":       os.path.join(REPO_ROOT_FOR_METHODS, "SimResult_Extraction", "model_epoch100__vaemodel"),
    "model_epoch100__vaemodel_sf_A":  os.path.join(REPO_ROOT_FOR_METHODS, "SimResult_Extraction", "model_epoch100__vaemodel_sf_A"),
    "model_epoch100__vaemodel_sf_B":  os.path.join(REPO_ROOT_FOR_METHODS, "SimResult_Extraction", "model_epoch100__vaemodel_sf_B"),
    "model_epoch100__vaemodel_sf_C":  os.path.join(REPO_ROOT_FOR_METHODS, "SimResult_Extraction", "model_epoch100__vaemodel_sf_C"),
    "model_nll__vaemodel_nll":        os.path.join(REPO_ROOT_FOR_METHODS, "SimResult_Extraction", "model_nll__vaemodel_nll"),
}

# ── Strategy color palette ──
_STRATEGY_PALETTE = {
    'model_epoch100_novae':             '#7f7f7f',
    'model_epoch100__vaemodel':         '#1f77b4',
    'model_nll__vaemodel_nll':          '#d62728',
    'model_epoch100__vaemodel_sf_A':    '#ff7f0e',
    'model_epoch100__vaemodel_sf_B':    '#9467bd',
    'model_epoch100__vaemodel_sf_C':    '#2ca02c',
}
_STRATEGY_FALLBACK_COLORS = ['#2ca02c', '#e377c2', '#bcbd22', '#17becf', '#7f7f7f']

# ── Helpers ──
def start_at_idx(data, idx):
    if idx == 0:
        return data.copy()
    out = data.copy()
    out[:-idx] = data[idx:]
    out[-idx:] = data[:idx]
    return out

def find_best_alignment_fft(sim_data, ref_data):
    sc = sim_data - np.mean(sim_data)
    rc = ref_data - np.mean(ref_data)
    cc = np.fft.ifft(np.fft.fft(sc) * np.conj(np.fft.fft(rc))).real
    best = np.argmax(cc)
    shifted = np.roll(sim_data, -best)
    return best, np.corrcoef(shifted, ref_data)[0, 1]

def align_to_reference(sim_r, sim_l, ref_data):
    sim_full = np.hstack((sim_r, sim_l)) * 180 / np.pi
    if len(ref_data) == 50:
        ref_up = np.interp(np.arange(100), np.arange(0, 100, 2), ref_data)
        idx, _ = find_best_alignment_fft(sim_full, ref_up)
    else:
        idx, _ = find_best_alignment_fft(sim_full, ref_data)
    return idx

def _check_full_cycle(arr, expected_len, label):
    """Sanity-check that hstack(R,L) sim trajectory has the expected length."""
    if len(arr) != expected_len:
        raise ValueError(
            f"{label}: expected length {expected_len} but got {len(arr)}. "
            f"This usually means N (nNodes) in the MATLAB simulation differs "
            f"from 50, breaking the half-cycle assumption."
        )

# ── Load reference data (once) ──
# Running refs
exp_data = scipy.io.loadmat('IK_average_running_HGC.mat', squeeze_me=True, simplify_cells=True)
qs = exp_data['Qsall']['data']
fukuchi_mean = np.vstack((qs[:, [10, 14, 16]], qs[:, [7, 13, 15]]))
fukuchi_std = np.zeros_like(fukuchi_mean)

# Falisse running reference. Both Falisse_<speed>_wMet.mat (single-speed dump)
# and Falisse2019_results.mat (multi-speed) exist; we keep the legacy
# .mat files as the default since their column layout is what
# joint_indices_falisse refers to.
_run_speed_num = FALISSE_RUN_SPEED.split('_')[-1]   # e.g. '273'
_walk_speed_num = FALISSE_WALK_SPEED.split('_')[-1]
_run_legacy = f'Falisse_{_run_speed_num}_wMet.mat'
_walk_legacy = f'Falisse_{_walk_speed_num}_wMet.mat'
if not os.path.exists(_run_legacy):
    print(f"WARNING: {_run_legacy} missing; falling back to Falisse_273_wMet.mat")
    _run_legacy = 'Falisse_273_wMet.mat'
if not os.path.exists(_walk_legacy):
    print(f"WARNING: {_walk_legacy} missing; falling back to Falisse_133_wMet.mat")
    _walk_legacy = 'Falisse_133_wMet.mat'

res_Falisse_run_orig = scipy.io.loadmat(_run_legacy)['ans']
if NORMALISE_FALISSE_MEAN:
    _fc_run = [joint_indices_falisse[j] for j in ("hip_flexion", "knee_angle", "ankle_angle")]
    for _i, _c in enumerate(_fc_run):
        res_Falisse_run_orig[:, _c] = (
            res_Falisse_run_orig[:, _c] - res_Falisse_run_orig[:, _c].mean()
            + fukuchi_mean[:, _i].mean()
        )

# Walking refs
winter_mean = (scipy.io.loadmat('Winter_normal_walk_mean.mat')["arr"].T * 180 / np.pi)[:50]
winter_std = ((scipy.io.loadmat('Winter_normal_walk_var.mat')["arr"].T ** 0.5) * 180 / np.pi)[:50]

res_Falisse_walk_orig = scipy.io.loadmat(_walk_legacy)['ans']
# NOTE: previously a per-joint sign-flip was auto-detected here by FFT
# correlation against Winter. Verified that BioMAC, Winter, and Falisse2019
# all use knee-flexion-negative convention, so the autoflip was harmless
# but fragile. Removed for reproducibility.
if NORMALISE_FALISSE_MEAN:
    for _i, _j in enumerate(("hip_flexion", "knee_angle", "ankle_angle")):
        _c = joint_indices_falisse[_j]
        res_Falisse_walk_orig[:, _c] = (
            res_Falisse_walk_orig[:, _c] - res_Falisse_walk_orig[:, _c].mean()
            + winter_mean[:, _i].mean()
        )

# No-VAE baselines
_novae_base = os.path.join(REPO_ROOT_FOR_METHODS, "SimResult_Extraction", "model_epoch100_novae")
res_running_novae = scipy.io.loadmat(os.path.join(_novae_base, "runningJoints_20260506_205812.mat"))['runningJoints']
res_walking_novae = scipy.io.loadmat(os.path.join(_novae_base, "runningJoints_20260506_212827.mat"))['runningJoints']

# GRF refs
winter_grf = scipy.io.loadmat('Winter_GRF.mat')
winter_grf_x_r = winter_grf['GRF_x_r_mean'].flatten()
winter_grf_y_r = winter_grf['GRF_y_r_mean'].flatten()
winter_grf_x_r_std = winter_grf['GRF_x_r_var'].flatten() ** 0.5
winter_grf_y_r_std = winter_grf['GRF_y_r_var'].flatten() ** 0.5

_fal = scipy.io.loadmat('Falisse2019_results.mat', squeeze_me=True, simplify_cells=True)
_fal_path = ('W_MetabolicEnergyRate_500','W_MuscleActivity_2000','W_JointAcceleration_50000',
             'W_PassiveTorque_1000','W_ArmExcitation_1000000','Power_MetabolicEnergyRate_2',
             'InitialGuessType_1','InitialGuessMode_0','InitialGuessCase_0',
             'WeaknessHipActuators_0','WeaknessAnklePlantarflexors_0','MetabolicEnergyModel_0',
             'ContactModel_1','Number_MeshIntervals_50','MaximumContractionVelocity_0','CoContraction_0')

def _falisse_grf(speed_key):
    node = _fal['Results_all'][speed_key]
    for k in _fal_path:
        node = node[k]
    return node['GRFs_opt'] / 100.0

def combine_grf_unshifted(grf_data, r_idx, l_idx, negate_left=False):
    r = grf_data[r_idx, :]
    l = -grf_data[l_idx, :] if negate_left else grf_data[l_idx, :]
    full = np.hstack((r, l))
    x_orig = np.linspace(0, 100, len(full))
    return np.interp(np.arange(100), x_orig, full)

def combine_grf_component(grf_data, r_idx, l_idx, shift_idx, negate_left=False):
    full_100 = combine_grf_unshifted(grf_data, r_idx, l_idx, negate_left=negate_left)
    if shift_idx:
        full_100 = start_at_idx(full_100, shift_idx)
    return full_100

# ── Evaluation functions ──

def eval_running_joints(vae_path):
    """Returns dict with metrics, per-joint metrics, plot bytes, and diagnostic text.

    Reports both:
      * MAE / Pearson R after FFT phase alignment (shape comparison;
        R is upward biased by construction).
      * RMSE_unaligned: RMSE without phase alignment, which captures both
        shape AND timing error and is *not* alignment-biased.
    """
    res_VAE = scipy.io.loadmat(vae_path)['runningJoints']
    res_Falisse = res_Falisse_run_orig.copy()
    res_novae = res_running_novae
    ref_len = len(fukuchi_mean)
    diag = []

    idx_VAE = align_to_reference(res_VAE[joint_indices["hip_flexion_r"]], res_VAE[joint_indices["hip_flexion_l"]], fukuchi_mean[:, 0])
    idx_novae = align_to_reference(res_novae[joint_indices["hip_flexion_r"]], res_novae[joint_indices["hip_flexion_l"]], fukuchi_mean[:, 0])
    _fh = res_Falisse[:, joint_indices_falisse["hip_flexion"]]
    _ci, _cr = find_best_alignment_fft(_fh, fukuchi_mean[:, 0])
    idx_fal = _ci if 5 < _ci < 95 else 0
    diag.append(f"phase shifts (samples, ref length {ref_len}): VAE={idx_VAE}, noVAE={idx_novae}, Falisse={idx_fal}")

    # Plot
    fig = plt.figure(figsize=(10, 7))
    joints = ["hip_flexion", "knee_angle", "ankle_angle"]
    jnames = ["Hip Flexion", "Knee Angle", "Ankle Angle"]
    errs = {"vae": 0, "novae": 0, "fal": 0}
    rs   = {"vae": 0, "novae": 0, "fal": 0}
    rmse_un = {"vae": 0, "novae": 0, "fal": 0}
    per_joint = []

    for i, joint in enumerate(joints):
        ax = fig.add_subplot(3, 1, i + 1)
        plt.title(jnames[i])
        dof_VAE_raw   = np.hstack((res_VAE[joint_indices[f"{joint}_r"]],   res_VAE[joint_indices[f"{joint}_l"]]))   * 180 / np.pi
        dof_novae_raw = np.hstack((res_novae[joint_indices[f"{joint}_r"]], res_novae[joint_indices[f"{joint}_l"]])) * 180 / np.pi
        _check_full_cycle(dof_VAE_raw,   ref_len, f"VAE running {joint}")
        _check_full_cycle(dof_novae_raw, ref_len, f"noVAE running {joint}")
        fal_raw = res_Falisse[:, joint_indices_falisse[joint]]

        dof_VAE   = start_at_idx(dof_VAE_raw,   idx_VAE)
        dof_novae = start_at_idx(dof_novae_raw, idx_novae)
        fal_d     = start_at_idx(fal_raw,       idx_fal)

        plt.plot(dof_VAE.T, color='blue', label='Effort + VAE', linewidth=2)
        plt.plot(dof_novae.T, color='black', linestyle='dotted', label='Effort Only', linewidth=2)
        plt.plot(fal_d, color='tab:red', label='Falisse2019', linewidth=2)
        plt.fill_between(range(ref_len), fukuchi_mean[:, i] - fukuchi_std[:, i],
                         fukuchi_mean[:, i] + fukuchi_std[:, i], color='gray', alpha=0.4, label='Fukuchi Mean')
        plt.xlabel('Gait Cycle (%)')
        plt.ylabel('Angle (degrees)')
        if i == 1:
            plt.legend(loc=(1.2, 0))
        plt.xlim(0, 100)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        ref = fukuchi_mean[:, i]
        # Aligned MAE / R (shape only)
        e_v = np.mean(np.abs(dof_VAE[:ref_len]   - ref))
        e_n = np.mean(np.abs(dof_novae[:ref_len] - ref))
        e_f = np.mean(np.abs(fal_d[:ref_len]     - ref))
        r_v = np.corrcoef(ref, dof_VAE[:ref_len]  )[0, 1]
        r_n = np.corrcoef(ref, dof_novae[:ref_len])[0, 1]
        r_f = np.corrcoef(ref, fal_d[:ref_len]    )[0, 1]
        # Unaligned RMSE (timing error included). For Falisse we keep the
        # bounded shift used in the legacy code (idx_fal already snapped
        # to 0 if outside [5,95]) since Falisse data does not start at
        # heel-strike by convention; the sim does (model.contact at t=0).
        rmse_v = float(np.sqrt(np.mean((dof_VAE_raw[:ref_len]   - ref) ** 2)))
        rmse_n = float(np.sqrt(np.mean((dof_novae_raw[:ref_len] - ref) ** 2)))
        rmse_f = float(np.sqrt(np.mean((fal_raw[:ref_len]       - ref) ** 2)))
        errs["vae"]   += e_v; errs["novae"]   += e_n; errs["fal"]   += e_f
        rs["vae"]     += r_v; rs["novae"]     += r_n; rs["fal"]     += r_f
        rmse_un["vae"]+= rmse_v; rmse_un["novae"]+= rmse_n; rmse_un["fal"]+= rmse_f
        per_joint.append({"joint": jnames[i],
                          "mae_vae": e_v, "mae_novae": e_n, "mae_fal": e_f,
                          "r_vae":  r_v, "r_novae":  r_n, "r_fal":  r_f,
                          "rmse_unaligned_vae": rmse_v,
                          "rmse_unaligned_novae": rmse_n,
                          "rmse_unaligned_fal": rmse_f})
        diag.append(
            f"  {jnames[i]:20s}: MAE VAE={e_v:.2f}  NoVAE={e_n:.2f}  Falisse={e_f:.2f} | "
            f"R VAE={r_v:.4f}  NoVAE={r_n:.4f}  Falisse={r_f:.4f} | "
            f"RMSE_unaligned VAE={rmse_v:.2f}  NoVAE={rmse_n:.2f}  Falisse={rmse_f:.2f}"
        )

    plt.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)

    metrics = {
        "MAE with prior": errs["vae"] / 3,
        "MAE w/o prior": errs["novae"] / 3,
        "MAE Falisse2019": errs["fal"] / 3,
        "R with prior": rs["vae"] / 3,
        "R w/o prior": rs["novae"] / 3,
        "R Falisse2019": rs["fal"] / 3,
        "RMSE_unaligned with prior": rmse_un["vae"] / 3,
        "RMSE_unaligned w/o prior":  rmse_un["novae"] / 3,
        "RMSE_unaligned Falisse2019": rmse_un["fal"] / 3,
    }
    diag.append(
        f"Mean MAE VAE={metrics['MAE with prior']:.2f}, NoVAE={metrics['MAE w/o prior']:.2f}, Falisse={metrics['MAE Falisse2019']:.2f}"
    )
    diag.append(
        f"Mean R   VAE={metrics['R with prior']:.4f}, NoVAE={metrics['R w/o prior']:.4f}, Falisse={metrics['R Falisse2019']:.4f}"
    )
    diag.append(
        f"Mean RMSE_unaligned VAE={metrics['RMSE_unaligned with prior']:.2f}, NoVAE={metrics['RMSE_unaligned w/o prior']:.2f}, Falisse={metrics['RMSE_unaligned Falisse2019']:.2f}"
    )
    return {"metrics": metrics, "per_joint": per_joint, "plot_png": buf.getvalue(), "diag": "\n".join(diag)}


def eval_running_joints_multi(strategies):
    """Multi-strategy running joint comparison plot.

    strategies: list of (label, path) tuples where label = model_group tag.
    Returns dict with 'plot_png' bytes and 'per_strategy' metrics dict, or None.
    """
    loaded = []
    for label, path in strategies:
        if path and os.path.exists(str(path)):
            try:
                res = scipy.io.loadmat(str(path))['runningJoints']
                loaded.append((label, res))
            except Exception as e:
                print(f"  [multi-run] Could not load {path}: {e}")
    if not loaded:
        return None

    ref_len = len(fukuchi_mean)
    joints  = ["hip_flexion", "knee_angle", "ankle_angle"]
    jnames  = ["Hip Flexion", "Knee Angle", "Ankle Angle"]

    idx_novae = align_to_reference(
        res_running_novae[joint_indices["hip_flexion_r"]],
        res_running_novae[joint_indices["hip_flexion_l"]],
        fukuchi_mean[:, 0])
    res_Fal = res_Falisse_run_orig.copy()
    idx_fal, _ = find_best_alignment_fft(res_Fal[:, joint_indices_falisse["hip_flexion"]], fukuchi_mean[:, 0])
    if not (5 < idx_fal < 95):
        idx_fal = 0
    idxs = {lbl: align_to_reference(
                res[joint_indices["hip_flexion_r"]],
                res[joint_indices["hip_flexion_l"]],
                fukuchi_mean[:, 0])
            for lbl, res in loaded}

    _fb = iter(_STRATEGY_FALLBACK_COLORS)
    colors = {lbl: _STRATEGY_PALETTE.get(lbl, next(_fb, '#333333')) for lbl, _ in loaded}

    fig = plt.figure(figsize=(11, 7))
    per_s = {lbl: {"mae": 0.0, "r": 0.0, "rmse_un": 0.0} for lbl, _ in loaded}
    for i, joint in enumerate(joints):
        ax = fig.add_subplot(3, 1, i + 1)
        plt.title(jnames[i])
        plt.fill_between(range(ref_len),
                         fukuchi_mean[:, i] - fukuchi_std[:, i],
                         fukuchi_mean[:, i] + fukuchi_std[:, i],
                         color='gray', alpha=0.35, label='Fukuchi Ref' if i == 0 else '')
        dn_raw = np.hstack((res_running_novae[joint_indices[f"{joint}_r"]],
                             res_running_novae[joint_indices[f"{joint}_l"]])) * 180 / np.pi
        plt.plot(start_at_idx(dn_raw, idx_novae), color='black', linestyle='dotted',
                 linewidth=1.5, label='noVAE' if i == 0 else '')
        plt.plot(start_at_idx(res_Fal[:, joint_indices_falisse[joint]], idx_fal),
                 color='tab:red', linewidth=1.5, label='Falisse2019' if i == 0 else '')
        ref_i = fukuchi_mean[:, i]
        for lbl, res in loaded:
            d_raw = np.hstack((res[joint_indices[f"{joint}_r"]],
                               res[joint_indices[f"{joint}_l"]])) * 180 / np.pi
            d = start_at_idx(d_raw, idxs[lbl])
            short = lbl.split('__')[-1] if '__' in lbl else lbl
            plt.plot(d, color=colors[lbl], linewidth=2, label=short if i == 0 else '')
            per_s[lbl]["mae"]     += np.mean(np.abs(d[:ref_len] - ref_i))
            per_s[lbl]["r"]       += float(np.corrcoef(ref_i, d[:ref_len])[0, 1])
            per_s[lbl]["rmse_un"] += float(np.sqrt(np.mean((d_raw[:ref_len] - ref_i) ** 2)))
        plt.xlabel('Gait Cycle (%)')
        plt.ylabel('Angle (\u00b0)')
        plt.xlim(0, 100)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        if i == 0:
            ax.legend(loc=(1.02, 0), fontsize=8)
    plt.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=130, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    n = len(joints)
    final = {lbl: {"MAE": v["mae"] / n, "R": v["r"] / n, "RMSE_un": v["rmse_un"] / n}
             for lbl, v in per_s.items()}
    return {"plot_png": buf.getvalue(), "per_strategy": final}


def eval_walking_joints(vae_path):
    """Returns dict with metrics, per-joint metrics, plot bytes, and diagnostic text.

    Same alignment + metric semantics as eval_running_joints. Walking is
    plotted with knee flexion shown as positive (display-only sign flip).
    """
    res_VAE = scipy.io.loadmat(vae_path)['runningJoints']
    res_Falisse = res_Falisse_walk_orig.copy()
    res_novae = res_walking_novae
    diag = []

    idx_VAE = align_to_reference(res_VAE[joint_indices["hip_flexion_r"]], res_VAE[joint_indices["hip_flexion_l"]], winter_mean[:, 0])
    idx_novae = align_to_reference(res_novae[joint_indices["hip_flexion_r"]], res_novae[joint_indices["hip_flexion_l"]], winter_mean[:, 0])
    whip100 = np.interp(np.arange(100), np.arange(0, 100, 2), winter_mean[:, 0])
    idx_fal, _ = find_best_alignment_fft(res_Falisse[:, joint_indices_falisse["hip_flexion"]], whip100)
    ref_len = len(whip100)
    diag.append(f"phase shifts (samples, ref length {ref_len}): VAE={idx_VAE}, noVAE={idx_novae}, Falisse={idx_fal}")

    fig = plt.figure(figsize=(6, 3))
    joints = ["hip_flexion", "knee_angle", "ankle_angle"]
    jnames = ["Hip Flexion", "Knee Flexion", "Ankle Plantarflexion"]
    errs = {"vae": 0, "novae": 0, "fal": 0}
    rs   = {"vae": 0, "novae": 0, "fal": 0}
    rmse_un = {"vae": 0, "novae": 0, "fal": 0}
    per_joint = []

    for i, joint in enumerate(joints):
        fig.add_subplot(2, 2, i + 1)
        plt.title(jnames[i])
        dof_VAE_raw   = np.hstack((res_VAE[joint_indices[f"{joint}_r"]],   res_VAE[joint_indices[f"{joint}_l"]]))   * 180 / np.pi
        dof_novae_raw = np.hstack((res_novae[joint_indices[f"{joint}_r"]], res_novae[joint_indices[f"{joint}_l"]])) * 180 / np.pi
        _check_full_cycle(dof_VAE_raw,   ref_len, f"VAE walking {joint}")
        _check_full_cycle(dof_novae_raw, ref_len, f"noVAE walking {joint}")

        dof_VAE = start_at_idx(dof_VAE_raw, idx_VAE) if idx_VAE else dof_VAE_raw.copy()
        dof_novae = start_at_idx(dof_novae_raw, idx_novae)
        fac = -1 if joint == "knee_angle" else 1  # display-only: knee flex shown positive
        fal_raw = res_Falisse[:, joint_indices_falisse[joint]]
        fal_d = start_at_idx(fac * fal_raw, idx_fal)

        plt.plot(fac * dof_VAE.T, color='blue', label='Effort + VAE', linewidth=2)
        plt.plot(fac * dof_novae.T, color='black', label='Effort Only', linewidth=2, linestyle='dotted')
        plt.plot(fal_d, color='tab:red', label='Falisse2019 w/ Met', linewidth=2)
        plt.fill_between(range(0, 100, 2), fac * winter_mean[:, i] - winter_std[:, i],
                         fac * winter_mean[:, i] + winter_std[:, i], color='gray', alpha=0.5, label='Winter Mean +/- Std Dev')
        plt.xlabel('Gait Cycle (%)')
        plt.ylabel('Angle (degrees)')
        plt.gca().spines['top'].set_visible(False)
        plt.gca().spines['right'].set_visible(False)
        plt.xlim(0, 100)

        winter_ref_100 = np.interp(np.arange(ref_len), np.arange(0, 100, 2), fac * winter_mean[:, i])
        # Aligned MAE / R
        e_v = np.mean(np.abs(fac * dof_VAE[:ref_len]   - winter_ref_100))
        e_n = np.mean(np.abs(fac * dof_novae[:ref_len] - winter_ref_100))
        e_f = np.mean(np.abs(fal_d[:ref_len]           - winter_ref_100))
        r_v = np.corrcoef(winter_ref_100, fac * dof_VAE[:ref_len]  )[0, 1]
        r_n = np.corrcoef(winter_ref_100, fac * dof_novae[:ref_len])[0, 1]
        r_f = np.corrcoef(winter_ref_100, fal_d[:ref_len]          )[0, 1]
        # Unaligned RMSE (timing error included)
        rmse_v = float(np.sqrt(np.mean((fac * dof_VAE_raw[:ref_len]   - winter_ref_100) ** 2)))
        rmse_n = float(np.sqrt(np.mean((fac * dof_novae_raw[:ref_len] - winter_ref_100) ** 2)))
        rmse_f = float(np.sqrt(np.mean((fac * fal_raw[:ref_len]       - winter_ref_100) ** 2)))
        errs["vae"]   += e_v; errs["novae"]   += e_n; errs["fal"]   += e_f
        rs["vae"]     += r_v; rs["novae"]     += r_n; rs["fal"]     += r_f
        rmse_un["vae"]+= rmse_v; rmse_un["novae"]+= rmse_n; rmse_un["fal"]+= rmse_f
        per_joint.append({"joint": jnames[i],
                          "mae_vae": e_v, "mae_novae": e_n, "mae_fal": e_f,
                          "r_vae":  r_v, "r_novae":  r_n, "r_fal":  r_f,
                          "rmse_unaligned_vae": rmse_v,
                          "rmse_unaligned_novae": rmse_n,
                          "rmse_unaligned_fal": rmse_f})
        diag.append(
            f"  {jnames[i]:20s}: MAE VAE={e_v:.2f}  NoVAE={e_n:.2f}  Falisse={e_f:.2f} | "
            f"R VAE={r_v:.4f}  NoVAE={r_n:.4f}  Falisse={r_f:.4f} | "
            f"RMSE_unaligned VAE={rmse_v:.2f}  NoVAE={rmse_n:.2f}  Falisse={rmse_f:.2f}"
        )

    # Legend subplot
    fig.add_subplot(2, 2, 4)
    plt.plot([0], color='blue', label='Effort + VAE', linewidth=2)
    plt.plot([], color='black', label='Effort Only', linewidth=2, linestyle='dotted')
    plt.plot([], color='tab:red', label='Falisse2019 w/ Met', linewidth=2)
    plt.fill_between([], [], [], color='gray', alpha=0.5, label='Winter Mean +/- Std Dev')
    for s in ['left', 'bottom', 'top', 'right']:
        plt.gca().spines[s].set_visible(False)
    plt.xticks([]); plt.yticks([])
    plt.legend(loc='center')
    plt.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)

    metrics = {
        "MAE with prior": errs["vae"] / 3,
        "MAE w/o prior": errs["novae"] / 3,
        "MAE Falisse2019": errs["fal"] / 3,
        "R with prior": rs["vae"] / 3,
        "R w/o prior": rs["novae"] / 3,
        "R Falisse2019": rs["fal"] / 3,
        "RMSE_unaligned with prior": rmse_un["vae"] / 3,
        "RMSE_unaligned w/o prior":  rmse_un["novae"] / 3,
        "RMSE_unaligned Falisse2019": rmse_un["fal"] / 3,
    }
    diag.append(
        f"Mean MAE VAE={metrics['MAE with prior']:.2f}, NoVAE={metrics['MAE w/o prior']:.2f}, Falisse={metrics['MAE Falisse2019']:.2f}"
    )
    diag.append(
        f"Mean R   VAE={metrics['R with prior']:.4f}, NoVAE={metrics['R w/o prior']:.4f}, Falisse={metrics['R Falisse2019']:.4f}"
    )
    diag.append(
        f"Mean RMSE_unaligned VAE={metrics['RMSE_unaligned with prior']:.2f}, NoVAE={metrics['RMSE_unaligned w/o prior']:.2f}, Falisse={metrics['RMSE_unaligned Falisse2019']:.2f}"
    )
    return {"metrics": metrics, "per_joint": per_joint, "plot_png": buf.getvalue(), "diag": "\n".join(diag)}


def eval_walking_joints_multi(strategies):
    """Multi-strategy walking joint comparison plot.

    strategies: list of (label, path) tuples where label = model_group tag.
    Returns dict with 'plot_png' bytes and 'per_strategy' metrics dict, or None.
    """
    loaded = []
    for label, path in strategies:
        if path and os.path.exists(str(path)):
            try:
                res = scipy.io.loadmat(str(path))['runningJoints']
                loaded.append((label, res))
            except Exception as e:
                print(f"  [multi-walk] Could not load {path}: {e}")
    if not loaded:
        return None

    whip100 = np.interp(np.arange(100), np.arange(0, 100, 2), winter_mean[:, 0])
    ref_len = len(whip100)
    joints  = ["hip_flexion", "knee_angle", "ankle_angle"]
    jnames  = ["Hip Flexion", "Knee Flexion", "Ankle Plantarflexion"]

    idx_novae = align_to_reference(
        res_walking_novae[joint_indices["hip_flexion_r"]],
        res_walking_novae[joint_indices["hip_flexion_l"]],
        winter_mean[:, 0])
    res_Fal = res_Falisse_walk_orig.copy()
    idx_fal, _ = find_best_alignment_fft(res_Fal[:, joint_indices_falisse["hip_flexion"]], whip100)
    idxs = {lbl: align_to_reference(
                res[joint_indices["hip_flexion_r"]],
                res[joint_indices["hip_flexion_l"]],
                winter_mean[:, 0])
            for lbl, res in loaded}

    _fb = iter(_STRATEGY_FALLBACK_COLORS)
    colors = {lbl: _STRATEGY_PALETTE.get(lbl, next(_fb, '#333333')) for lbl, _ in loaded}

    fig = plt.figure(figsize=(11, 7))
    per_s = {lbl: {"mae": 0.0, "r": 0.0, "rmse_un": 0.0} for lbl, _ in loaded}
    for i, joint in enumerate(joints):
        ax = fig.add_subplot(3, 1, i + 1)
        fac = -1 if joint == "knee_angle" else 1
        plt.title(jnames[i])
        ref_i = np.interp(np.arange(ref_len), np.arange(0, 100, 2), fac * winter_mean[:, i])
        plt.fill_between(range(0, 100, 2),
                         fac * winter_mean[:, i] - winter_std[:, i],
                         fac * winter_mean[:, i] + winter_std[:, i],
                         color='gray', alpha=0.35, label='Winter Ref' if i == 0 else '')
        dn_raw = np.hstack((res_walking_novae[joint_indices[f"{joint}_r"]],
                             res_walking_novae[joint_indices[f"{joint}_l"]])) * 180 / np.pi
        plt.plot(fac * start_at_idx(dn_raw, idx_novae), color='black', linestyle='dotted',
                 linewidth=1.5, label='noVAE' if i == 0 else '')
        fal_j = res_Fal[:, joint_indices_falisse[joint]]
        plt.plot(fac * start_at_idx(fal_j, idx_fal), color='tab:red', linewidth=1.5,
                 label='Falisse2019' if i == 0 else '')
        for lbl, res in loaded:
            d_raw = np.hstack((res[joint_indices[f"{joint}_r"]],
                               res[joint_indices[f"{joint}_l"]])) * 180 / np.pi
            d = fac * start_at_idx(d_raw, idxs[lbl])
            short = lbl.split('__')[-1] if '__' in lbl else lbl
            plt.plot(d, color=colors[lbl], linewidth=2, label=short if i == 0 else '')
            per_s[lbl]["mae"]     += np.mean(np.abs(d[:ref_len] - ref_i))
            per_s[lbl]["r"]       += float(np.corrcoef(ref_i, d[:ref_len])[0, 1])
            per_s[lbl]["rmse_un"] += float(np.sqrt(np.mean((fac * d_raw[:ref_len] - ref_i) ** 2)))
        plt.xlabel('Gait Cycle (%)')
        plt.ylabel('Angle (\u00b0)')
        plt.xlim(0, 100)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        if i == 0:
            ax.legend(loc=(1.02, 0), fontsize=8)
    plt.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=130, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    n = len(joints)
    final = {lbl: {"MAE": v["mae"] / n, "R": v["r"] / n, "RMSE_un": v["rmse_un"] / n}
             for lbl, v in per_s.items()}
    return {"plot_png": buf.getvalue(), "per_strategy": final}


GRF_DIR = os.path.join(EVAL_DIR, 'grf_per_model')

def _load_novae_grf(mode):
    """Load noVAE GRF baseline. mode='walking' or 'running'."""
    # Try per-model dir first, then fall back to old static files
    pm = os.path.join(GRF_DIR, f'{mode}GRF__noVAE.mat')
    if os.path.exists(pm):
        return scipy.io.loadmat(pm)[f'{mode}GRF_noVAE']
    static = os.path.join(EVAL_DIR, f'{mode}_GRF.mat')
    if os.path.exists(static):
        d = scipy.io.loadmat(static)
        key = f'{mode}GRF_noVAE'
        if key in d:
            return d[key]
    return None


def eval_walking_grf(model_group, model_type):
    """Evaluate walking GRF for a specific model. Returns metrics + plot, or None."""
    tag = f"{model_group}__{model_type}"
    grf_file = os.path.join(GRF_DIR, f'walkingGRF__{tag}.mat')
    if not os.path.exists(grf_file):
        return None
    wGRF_VAE = scipy.io.loadmat(grf_file)['walkingGRF_VAE']
    wGRF_noVAE = _load_novae_grf('walking')
    falisse_grf_walk = _falisse_grf(FALISSE_WALK_SPEED)
    fgc = {'Fore-Aft GRF': 0, 'Vertical GRF': 1, 'Lateral GRF': 2}
    diag = []

    _wv100 = np.interp(np.arange(100), np.arange(0, 100, 2), winter_grf_y_r)
    idx_vae, _ = find_best_alignment_fft(combine_grf_unshifted(wGRF_VAE, 1, 7), _wv100)
    idx_novae = 0
    if wGRF_noVAE is not None and wGRF_noVAE.size > 0:
        idx_novae, _ = find_best_alignment_fft(combine_grf_unshifted(wGRF_noVAE, 1, 7), _wv100)
    idx_fal, _ = find_best_alignment_fft(falisse_grf_walk[:, fgc['Vertical GRF']], _wv100)
    diag.append(f"GRF walk shifts: VAE={idx_vae}, noVAE={idx_novae}, Falisse={idx_fal}")

    grf_labels = ['Vertical GRF', 'Fore-Aft GRF', 'Lateral GRF']
    grf_ri = [1, 0, 2]; grf_li = [7, 6, 8]
    w_ref = {'Vertical GRF': {'mean': winter_grf_y_r, 'std': winter_grf_y_r_std},
             'Fore-Aft GRF': {'mean': winter_grf_x_r, 'std': winter_grf_x_r_std}}

    fig = plt.figure(figsize=(8, 5))
    for i in range(3):
        fig.add_subplot(2, 2, i + 1)
        label = grf_labels[i]
        plt.title(label)
        neg = (label == 'Lateral GRF')
        gv = combine_grf_component(wGRF_VAE, grf_ri[i], grf_li[i], idx_vae, negate_left=neg)
        plt.plot(gv, color='blue', label='Effort + VAE', linewidth=2)
        if wGRF_noVAE is not None and wGRF_noVAE.size > 0:
            gn = combine_grf_component(wGRF_noVAE, grf_ri[i], grf_li[i], idx_novae, negate_left=neg)
            plt.plot(gn, color='black', label='Effort Only', linewidth=2, linestyle='dotted')
        gf = start_at_idx(falisse_grf_walk[:, fgc[label]], idx_fal)
        plt.plot(gf, color='tab:red', label='Falisse2019 w/ Met', linewidth=2)
        if label in w_ref:
            w = w_ref[label]
            x_w = np.arange(0, 100, 2)
            plt.fill_between(x_w, w['mean'] - w['std'], w['mean'] + w['std'], color='gray', alpha=0.4, label='Winter Mean +/- Std Dev')
        plt.xlabel('Gait Cycle (%)'); plt.ylabel('Force (BW)')
        plt.gca().spines['top'].set_visible(False); plt.gca().spines['right'].set_visible(False)
        plt.xlim(0, 100)

    fig.add_subplot(2, 2, 4)
    plt.plot([0], color='blue', label='Effort + VAE', linewidth=2)
    plt.plot([], color='black', label='Effort Only', linewidth=2, linestyle='dotted')
    plt.plot([], color='tab:red', label='Falisse2019 w/ Met', linewidth=2)
    plt.fill_between([], [], [], color='gray', alpha=0.4, label='Winter Mean +/- Std Dev')
    for s in ['left', 'bottom', 'top', 'right']:
        plt.gca().spines[s].set_visible(False)
    plt.xticks([]); plt.yticks([])
    plt.legend(loc='center')
    plt.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)

    grf_metrics = {}
    for label in ['Vertical GRF', 'Fore-Aft GRF']:
        i = grf_labels.index(label)
        gv = combine_grf_component(wGRF_VAE, grf_ri[i], grf_li[i], idx_vae)
        wm = w_ref[label]['mean']
        m = {"MAE VAE": np.mean(np.abs(gv[::2] - wm)), "R VAE": np.corrcoef(gv[::2], wm)[0, 1]}
        if wGRF_noVAE is not None and wGRF_noVAE.size > 0:
            gn = combine_grf_component(wGRF_noVAE, grf_ri[i], grf_li[i], idx_novae)
            m["MAE NoVAE"] = np.mean(np.abs(gn[::2] - wm))
            m["R NoVAE"] = np.corrcoef(gn[::2], wm)[0, 1]
        gf = start_at_idx(falisse_grf_walk[:, fgc[label]], idx_fal)
        m["MAE Falisse"] = np.mean(np.abs(gf[::2] - wm))
        m["R Falisse"] = np.corrcoef(gf[::2], wm)[0, 1]
        grf_metrics[label] = m
        parts = [f"MAE VAE={m['MAE VAE']:.4f}"]
        if 'MAE NoVAE' in m:
            parts.append(f"NoVAE={m['MAE NoVAE']:.4f}")
        parts.append(f"Falisse={m['MAE Falisse']:.4f}")
        parts.append(f"| R VAE={m['R VAE']:.4f}")
        if 'R NoVAE' in m:
            parts.append(f"NoVAE={m['R NoVAE']:.4f}")
        parts.append(f"Falisse={m['R Falisse']:.4f}")
        diag.append(f"{label}: {', '.join(parts)}")
    diag.append("Lateral GRF: no Winter reference available.")
    return {"metrics": grf_metrics, "plot_png": buf.getvalue(), "diag": "\n".join(diag)}


def eval_running_grf(model_group, model_type):
    """Evaluate running GRF for a specific model. Returns metrics + plot, or None."""
    tag = f"{model_group}__{model_type}"
    grf_file = os.path.join(GRF_DIR, f'runningGRF__{tag}.mat')
    if not os.path.exists(grf_file):
        return None
    rGRF_VAE = scipy.io.loadmat(grf_file)['runningGRF_VAE']
    rGRF_noVAE = _load_novae_grf('running')
    falisse_grf_run = _falisse_grf(FALISSE_RUN_SPEED)
    fgc = {'Fore-Aft GRF': 0, 'Vertical GRF': 1, 'Lateral GRF': 2}
    diag = []

    _fv = falisse_grf_run[:, fgc['Vertical GRF']]
    idx_fal = 0
    idx_vae, _ = find_best_alignment_fft(combine_grf_unshifted(rGRF_VAE, 1, 7), _fv)
    idx_novae = 0
    if rGRF_noVAE is not None and rGRF_noVAE.size > 0:
        idx_novae, _ = find_best_alignment_fft(combine_grf_unshifted(rGRF_noVAE, 1, 7), _fv)
    diag.append(f"GRF run shifts: VAE={idx_vae}, noVAE={idx_novae}, Falisse={idx_fal}")

    grf_labels = ['Vertical GRF', 'Fore-Aft GRF', 'Lateral GRF']
    grf_ri = [1, 0, 2]; grf_li = [7, 6, 8]

    fig = plt.figure(figsize=(7, 7))
    for i, label in enumerate(grf_labels):
        fig.add_subplot(3, 1, i + 1)
        plt.title(label)
        neg = (label == 'Lateral GRF')
        gv = combine_grf_component(rGRF_VAE, grf_ri[i], grf_li[i], idx_vae, negate_left=neg)
        plt.plot(gv, color='blue', label='Effort + VAE', linewidth=2)
        if rGRF_noVAE is not None and rGRF_noVAE.size > 0:
            gn = combine_grf_component(rGRF_noVAE, grf_ri[i], grf_li[i], idx_novae, negate_left=neg)
            plt.plot(gn, color='black', label='Effort Only', linewidth=2, linestyle='dotted')
        gf = start_at_idx(falisse_grf_run[:, fgc[label]], idx_fal)
        plt.plot(gf, color='tab:red', label='Falisse2019 w/ Met', linewidth=2)
        plt.xlabel('Gait Cycle (%)'); plt.ylabel('Force (BW)')
        plt.gca().spines['top'].set_visible(False); plt.gca().spines['right'].set_visible(False)
        plt.xlim(0, 100)
        if i == 0:
            plt.legend(loc='best')
    plt.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)

    # Compute MAE/R per component vs Falisse2019 (only reference available for running GRF).
    grf_metrics = {}
    for label in ['Vertical GRF', 'Fore-Aft GRF']:
        i = grf_labels.index(label)
        gv = combine_grf_component(rGRF_VAE, grf_ri[i], grf_li[i], idx_vae)
        # Sim is 100 samples after combine; Falisse running ref is also 100 samples.
        ref = falisse_grf_run[:, fgc[label]]
        if len(ref) != len(gv):
            ref = np.interp(np.linspace(0, 1, len(gv)), np.linspace(0, 1, len(ref)), ref)
        m = {"MAE VAE vs Falisse": float(np.mean(np.abs(gv - ref))),
             "R VAE vs Falisse":   float(np.corrcoef(gv, ref)[0, 1])}
        if rGRF_noVAE is not None and rGRF_noVAE.size > 0:
            gn = combine_grf_component(rGRF_noVAE, grf_ri[i], grf_li[i], idx_novae)
            m["MAE NoVAE vs Falisse"] = float(np.mean(np.abs(gn - ref)))
            m["R NoVAE vs Falisse"]   = float(np.corrcoef(gn, ref)[0, 1])
        grf_metrics[label] = m
        parts = [f"MAE VAE={m['MAE VAE vs Falisse']:.4f}"]
        if 'MAE NoVAE vs Falisse' in m:
            parts.append(f"NoVAE={m['MAE NoVAE vs Falisse']:.4f}")
        parts.append(f"| R VAE={m['R VAE vs Falisse']:.4f}")
        if 'R NoVAE vs Falisse' in m:
            parts.append(f"NoVAE={m['R NoVAE vs Falisse']:.4f}")
        diag.append(f"{label} vs Falisse2019: {', '.join(parts)}")
    diag.append("Note: running GRF has no Winter reference; only Falisse2019 used.")
    return {"metrics": grf_metrics, "plot_png": buf.getvalue(), "diag": "\n".join(diag)}


# ── Read input Excel ──
def _resolve_mat_path(p, mode='any'):
    """Resolve p to an existing .mat file.

    p may be:
      * A full path ending in .mat  → returned as-is if the file exists.
      * A directory path            → searches for a .mat file inside.
        mode='run'  selects the newest file matching *_run.mat
        mode='walk' selects the newest file matching *_walk.mat
        mode='any'  selects the newest .mat file regardless of name
        Falls back to newest .mat if no mode-tagged file is found.
    Returns None if nothing valid can be found.
    """
    if not p:
        return None
    p = str(p).strip()
    if not p:
        return None
    if p.endswith('.mat'):
        return p if os.path.isfile(p) else None
    if os.path.isdir(p):
        mats = sorted(
            [os.path.join(p, f) for f in os.listdir(p) if f.endswith('.mat')],
            key=os.path.getmtime, reverse=True,
        )
        if not mats:
            return None
        if mode in ('run', 'walk'):
            tagged = [m for m in mats if os.path.basename(m).endswith(f'_{mode}.mat')]
            if tagged:
                return tagged[0]
        return mats[0]
    return None


def _pick_walk_run_in_type_dir(type_dir):
    """Return (walk_path, run_path) — newest .mat for each. None if missing."""
    try:
        files = os.listdir(type_dir)
    except OSError:
        return None, None
    mats = [os.path.join(type_dir, f) for f in files if f.endswith('.mat')]
    walk = sorted([m for m in mats if m.endswith('_walk.mat')],
                  key=os.path.getmtime, reverse=True)
    # Running file: starts with running_VAE_ OR running_noVAE_, not walk-tagged,
    # and not a standing file. We accept anything starting with 'running'.
    run = sorted([m for m in mats
                  if not m.endswith('_walk.mat')
                  and os.path.basename(m).lower().startswith('running')],
                 key=os.path.getmtime, reverse=True)
    return (walk[0] if walk else None,
            run[0]  if run  else None)


def _pick_walk_from_dir(type_dir):
    """Return the newest walk .mat from type_dir (files ending in _walk.mat)."""
    try:
        files = os.listdir(type_dir)
    except OSError:
        return None
    mats = [os.path.join(type_dir, f) for f in files if f.endswith('_walk.mat')]
    if not mats:
        return None
    return sorted(mats, key=os.path.getmtime, reverse=True)[0]


def _pick_run_from_dir(type_dir):
    """Return the newest run .mat from type_dir (files ending in _run.mat)."""
    try:
        files = os.listdir(type_dir)
    except OSError:
        return None
    mats = [os.path.join(type_dir, f) for f in files if f.endswith('_run.mat')]
    if not mats:
        return None
    return sorted(mats, key=os.path.getmtime, reverse=True)[0]


def _get_run_walk_dirs(method_dir):
    """Return (run_dir, walk_dir) for a method base directory.

    STRICT: Only checks for split directories using the _run / _walk suffix:
      {method_dir}_run/   → used for running simulation results
      {method_dir}_walk/  → used for walking simulation results
    The base directory is NOT used. Returns None for missing dirs.
    """
    run_dir  = (method_dir + '_run')  if os.path.isdir(method_dir + '_run')  else None
    walk_dir = (method_dir + '_walk') if os.path.isdir(method_dir + '_walk') else None
    return run_dir, walk_dir


def discover_entries():
    """Auto-discover (method, model_type) pairs from METHOD_DIRS.

    Replaces the legacy SimPathAutoTest.xlsx-based read_input_excel().
    Returns one entry per (method, model_type) where at least one of
    walking/running .mat files exists.

    STRICT: Only looks for _run / _walk split directories. The base directory
    is not used. If neither _run nor _walk exists for a model, it is skipped.
    """
    entries = []
    for method_label, method_dir in METHOD_DIRS.items():
        run_dir, walk_dir = _get_run_walk_dirs(method_dir)

        if run_dir is None and walk_dir is None:
            print(f"  [discover] skip {method_label}: no _run or _walk directory found")
            continue

        # Collect type subdirs from both run and walk dirs (union)
        def _subdirs(d):
            if not d or not os.path.isdir(d):
                return []
            return [x for x in os.listdir(d) if os.path.isdir(os.path.join(d, x))]

        type_names = sorted(set(_subdirs(run_dir) + _subdirs(walk_dir)))
        if not type_names:
            print(f"  [discover] skip {method_label}: no type subdirs found")
            continue

        for type_name in type_names:
            run_type_dir  = os.path.join(run_dir,  type_name) if run_dir else None
            walk_type_dir = os.path.join(walk_dir, type_name) if walk_dir else None

            walk_path = _pick_walk_from_dir(walk_type_dir) if walk_type_dir else None
            run_path  = _pick_run_from_dir(run_type_dir) if run_type_dir else None

            if walk_path is None and run_path is None:
                print(f"  [discover] skip {method_label}/{type_name}: no run/walk .mat")
                continue
            entries.append({
                "name":      f"{method_label}/{type_name}",
                "model":     method_label,
                "type":      type_name,
                "walk_path": walk_path,
                "run_path":  run_path,
            })
            print(f"  [discover] {method_label}/{type_name}:"
                  f" walk={'Y' if walk_path else '-'} run={'Y' if run_path else '-'}")
    return entries


def read_input_excel(path):
    wb = openpyxl.load_workbook(path)
    ws = wb.active
    entries = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        if not row or not row[0]:
            continue
        # Support 4-column format: (name, strategy_label, walk_path, run_path)
        # and legacy 3-column:    (name, walk_path, run_path)
        if len(row) >= 4 and row[3] is not None and str(row[3]).strip().startswith('/'):
            name, strategy_override = row[0], str(row[1])
            walk_path, run_path = row[2], row[3]
        else:
            name, strategy_override = row[0], None
            walk_path = row[1] if len(row) > 1 else None
            run_path  = row[2] if len(row) > 2 else None
        if not name:
            continue
        # Resolve directory paths → specific .mat file by speed suffix
        walk_path = _resolve_mat_path(walk_path, 'walk')
        run_path  = _resolve_mat_path(run_path,  'run')
        valid_walk = walk_path is not None
        valid_run  = run_path  is not None
        if not valid_walk and not valid_run:
            print(f"SKIP {name}: no valid paths")
            continue
        # Derive model group and type from the resolved path
        ref_path = walk_path if valid_walk else run_path
        parts = ref_path.split('/')
        try:
            # Try known root markers first
            for marker in ('SimResult_Extraction', 'IntroductionExamples'):
                if marker in parts:
                    sri = parts.index(marker)
                    model_group = parts[sri + 1]
                    model_type  = parts[sri + 2]
                    break
            else:
                raise ValueError("no known marker")
        except (ValueError, IndexError):
            # General fallback: .../model_group/model_type/file.mat
            model_group = parts[-3] if len(parts) >= 3 else "unknown"
            model_type  = parts[-2] if len(parts) >= 2 else name
        if strategy_override:
            model_group = strategy_override
        entries.append({
            "name": name, "model": model_group, "type": model_type,
            "walk_path": walk_path,
            "run_path":  run_path,
        })
    return entries


# ── Write output Excel (multi-sheet, intuitive comparison) ──

# Styling constants
_HEADER_FILL  = PatternFill('solid', fgColor='1F4E78')
_SUBHEAD_FILL = PatternFill('solid', fgColor='2E75B6')
_HEADER_FONT  = Font(bold=True, color='FFFFFF', size=11)
_SUBHEAD_FONT = Font(bold=True, color='FFFFFF', size=10)
_TITLE_FONT   = Font(bold=True, color='1F4E78', size=14)
_NOTE_FONT    = Font(italic=True, color='808080', size=9)
_BORDER_THIN  = Border(left=Side(style='thin', color='BFBFBF'),
                       right=Side(style='thin', color='BFBFBF'),
                       top=Side(style='thin', color='BFBFBF'),
                       bottom=Side(style='thin', color='BFBFBF'))

# Color scales: low=green, mid=yellow, high=red (good for MAE/RMSE).
_MAE_SCALE = ColorScaleRule(start_type='min', start_color='63BE7B',
                            mid_type='percentile', mid_value=50, mid_color='FFEB84',
                            end_type='max', end_color='F8696B')
# Inverse for R: low=red, mid=yellow, high=green.
_R_SCALE   = ColorScaleRule(start_type='min', start_color='F8696B',
                            mid_type='percentile', mid_value=50, mid_color='FFEB84',
                            end_type='max', end_color='63BE7B')
# Improvement vs noVAE (positive = better than noVAE = green): inverse coloring of MAE.
_IMPROVE_SCALE = ColorScaleRule(start_type='min', start_color='F8696B',
                                mid_type='num', mid_value=0, mid_color='FFFFFF',
                                end_type='max', end_color='63BE7B')


def _add_plot(ws, png_bytes, col, row, width, height, tmp_files):
    tf = NamedTemporaryFile(suffix='.png', delete=False)
    tf.write(png_bytes); tf.close()
    tmp_files.append(tf.name)
    img = XlImage(tf.name)
    img.width = width; img.height = height
    ws.add_image(img, f"{get_column_letter(col)}{row}")


def _style_header(ws, row, n_cols, fill=_HEADER_FILL, font=_HEADER_FONT):
    for c in range(1, n_cols + 1):
        cell = ws.cell(row=row, column=c)
        cell.fill = fill
        cell.font = font
        cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        cell.border = _BORDER_THIN


def _set_widths(ws, widths):
    for ci, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(ci)].width = w


def _build_summary_rows(results):
    """One flat dict per (model, type) with all key metrics for the leaderboard."""
    rows = []
    for r in results:
        model, mtype = r["model"], r["type"]
        rj = r.get("running_joints") or {}
        wj = r.get("walking_joints") or {}
        rg = r.get("running_grf") or {}
        wg = r.get("walking_grf") or {}
        rj_m = rj.get("metrics", {})
        wj_m = wj.get("metrics", {})
        wg_m = wg.get("metrics", {})  # {label: {key:val}}
        rg_m = rg.get("metrics", {})

        def _safe(d, k):
            v = d.get(k)
            try:
                return float(v) if v is not None else None
            except (TypeError, ValueError):
                return None

        run_mae_vae   = _safe(rj_m, "MAE with prior")
        run_mae_novae = _safe(rj_m, "MAE w/o prior")
        run_mae_fal   = _safe(rj_m, "MAE Falisse2019")
        run_r_vae     = _safe(rj_m, "R with prior")
        run_rmse_vae  = _safe(rj_m, "RMSE_unaligned with prior")
        run_rmse_nov  = _safe(rj_m, "RMSE_unaligned w/o prior")

        wlk_mae_vae   = _safe(wj_m, "MAE with prior")
        wlk_mae_novae = _safe(wj_m, "MAE w/o prior")
        wlk_mae_fal   = _safe(wj_m, "MAE Falisse2019")
        wlk_r_vae     = _safe(wj_m, "R with prior")
        wlk_rmse_vae  = _safe(wj_m, "RMSE_unaligned with prior")
        wlk_rmse_nov  = _safe(wj_m, "RMSE_unaligned w/o prior")

        # Walking GRF: take Vertical + ForeAft mean
        def _grf_avg(grf_metrics, key_pattern):
            vals = []
            for label in ("Vertical GRF", "Fore-Aft GRF"):
                m = grf_metrics.get(label, {})
                v = m.get(key_pattern)
                if v is not None:
                    vals.append(float(v))
            return float(np.mean(vals)) if vals else None

        wgrf_mae_vae   = _grf_avg(wg_m, "MAE VAE")
        wgrf_mae_novae = _grf_avg(wg_m, "MAE NoVAE")
        wgrf_mae_fal   = _grf_avg(wg_m, "MAE Falisse")
        wgrf_r_vae     = _grf_avg(wg_m, "R VAE")
        rgrf_mae_vae   = _grf_avg(rg_m, "MAE VAE vs Falisse")
        rgrf_mae_novae = _grf_avg(rg_m, "MAE NoVAE vs Falisse")
        rgrf_r_vae     = _grf_avg(rg_m, "R VAE vs Falisse")

        # Improvement vs noVAE (positive = VAE better)
        imp_run = (run_mae_novae - run_mae_vae) if (run_mae_vae is not None and run_mae_novae is not None) else None
        imp_wlk = (wlk_mae_novae - wlk_mae_vae) if (wlk_mae_vae is not None and wlk_mae_novae is not None) else None

        # Composite joint score (lower = better): mean of Run/Walk MAE_VAE.
        joint_parts = [v for v in (run_mae_vae, wlk_mae_vae) if v is not None]
        joint_score = float(np.mean(joint_parts)) if joint_parts else None

        rows.append({
            "model": model, "type": mtype, "name": r.get("name", ""),
            "run_mae_vae": run_mae_vae, "run_mae_novae": run_mae_novae, "run_mae_fal": run_mae_fal,
            "run_r_vae": run_r_vae, "run_rmse_vae": run_rmse_vae, "run_rmse_nov": run_rmse_nov,
            "wlk_mae_vae": wlk_mae_vae, "wlk_mae_novae": wlk_mae_novae, "wlk_mae_fal": wlk_mae_fal,
            "wlk_r_vae": wlk_r_vae, "wlk_rmse_vae": wlk_rmse_vae, "wlk_rmse_nov": wlk_rmse_nov,
            "wgrf_mae_vae": wgrf_mae_vae, "wgrf_mae_novae": wgrf_mae_novae,
            "wgrf_mae_fal": wgrf_mae_fal, "wgrf_r_vae": wgrf_r_vae,
            "rgrf_mae_vae": rgrf_mae_vae, "rgrf_mae_novae": rgrf_mae_novae,
            "rgrf_r_vae": rgrf_r_vae,
            "imp_run": imp_run, "imp_wlk": imp_wlk, "joint_score": joint_score,
        })
    return rows


def _verdict(sr, eps=0.5):
    """Compact text verdict: does VAE beat the noVAE baseline?

    eps (\u00b0) is the noise tolerance below which an improvement is treated as 'tie'.
    """
    ir, iw = sr.get("imp_run"), sr.get("imp_wlk")
    if ir is None and iw is None:
        return "?"
    def cls(x):
        if x is None: return None
        if x >  eps: return "win"
        if x < -eps: return "loss"
        return "tie"
    cr, cw = cls(ir), cls(iw)
    pair = (cr, cw)
    if pair == ("win", "win"):                       return "\u2713\u2713 strong"
    if "loss" in pair and "win" not in pair:         return "\u2717 regression"
    if "win" in pair and "loss" not in pair:         return "\u2713 partial"
    if "win" in pair and "loss" in pair:             return "\u2248 mixed"
    return "\u2248 tie"


def _write_leaderboard(wb, srows):
    ws = wb.create_sheet("Leaderboard")

    ws.cell(row=1, column=1, value="Model leaderboard \u2014 lower MAE/RMSE is better, higher R is better").font = _TITLE_FONT
    ws.cell(row=2, column=1,
            value=f"Sorted by Joint Score (mean of Run+Walk MAE \u00b0). "
                  f"Falisse columns use {FALISSE_RUN_SPEED}/{FALISSE_WALK_SPEED}. "
                  f"R is FFT-aligned (upward biased). RMSE is unaligned. "
                  f"Verdict: \u2713\u2713 = beats noVAE in BOTH run+walk; \u2713 = beats in one; \u2248 = tie/mixed; \u2717 = worse in both."
            ).font = _NOTE_FONT
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=24)
    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=24)

    # ── Reference baselines banner (rows 3-4) ──
    # noVAE / Falisse values are constants across all models, so just take from the first row.
    ref_src = next((s for s in srows if s["run_mae_novae"] is not None), srows[0] if srows else None)
    if ref_src is not None:
        ws.cell(row=3, column=1, value="Reference baselines (constant across models)").font = Font(bold=True, color='1F4E78', size=10)
        ws.merge_cells(start_row=3, start_column=1, end_row=3, end_column=24)
        ws.cell(row=3, column=1).fill = PatternFill('solid', fgColor='DDEBF7')

        labels = ["Source", "Run joints MAE (\u00b0)", "Walk joints MAE (\u00b0)",
                  "Walk GRF MAE (BW)", "Run GRF MAE (BW)"]
        for j, lab in enumerate(labels):
            c = ws.cell(row=4, column=1 + j * 2, value=lab)
            c.font = Font(bold=True, color='1F4E78', size=9)
            c.fill = PatternFill('solid', fgColor='DDEBF7')
            ws.merge_cells(start_row=4, start_column=1 + j * 2, end_row=4, end_column=2 + j * 2)

        def _put_ref(row, label, run, walk, wgrf, rgrf, color):
            cells = [
                (1,  label),
                (3,  f"{run:.2f}"  if run  is not None else "n/a"),
                (5,  f"{walk:.2f}" if walk is not None else "n/a"),
                (7,  f"{wgrf:.3f}" if wgrf is not None else "n/a"),
                (9,  f"{rgrf:.3f}" if rgrf is not None else "n/a"),
            ]
            for col, val in cells:
                c = ws.cell(row=row, column=col, value=val)
                c.fill = PatternFill('solid', fgColor=color)
                c.font = Font(bold=True, size=10)
                c.alignment = Alignment(horizontal='center')
                ws.merge_cells(start_row=row, start_column=col, end_row=row,
                               end_column=col + 1)

        _put_ref(5, "Effort-only (noVAE)",
                 ref_src.get("run_mae_novae"), ref_src.get("wlk_mae_novae"),
                 ref_src.get("wgrf_mae_novae"), ref_src.get("rgrf_mae_novae"),
                 'F4CCCC')
        _put_ref(6, f"Falisse2019 ({FALISSE_RUN_SPEED}/{FALISSE_WALK_SPEED})",
                 ref_src.get("run_mae_fal"), ref_src.get("wlk_mae_fal"),
                 ref_src.get("wgrf_mae_fal"), None,
                 'D9EAD3')

    # Two-row header: top row groups, second row metric names.
    g_row, h_row = 8, 9
    groups = [
        ("Model",        ["Rank", "Model", "Type"]),
        ("Running joints (\u00b0)", ["MAE VAE", "MAE noVAE", "MAE Falisse", "\u0394 vs noVAE", "R VAE", "RMSE_un VAE"]),
        ("Walking joints (\u00b0)", ["MAE VAE", "MAE noVAE", "MAE Falisse", "\u0394 vs noVAE", "R VAE", "RMSE_un VAE"]),
        ("Walking GRF (BW)",    ["MAE VAE", "MAE noVAE", "MAE Falisse", "R VAE"]),
        ("Running GRF (BW)",    ["MAE VAE", "MAE noVAE", "R VAE"]),
        ("Score",        ["Joint Score"]),
        ("vs noVAE",     ["Verdict"]),
    ]
    col = 1
    for gname, cols in groups:
        if len(cols) == 1:
            ws.cell(row=g_row, column=col, value=gname)
            ws.merge_cells(start_row=g_row, start_column=col, end_row=g_row, end_column=col)
        else:
            ws.cell(row=g_row, column=col, value=gname)
            ws.merge_cells(start_row=g_row, start_column=col, end_row=g_row, end_column=col + len(cols) - 1)
        for j, hname in enumerate(cols):
            ws.cell(row=h_row, column=col + j, value=hname)
        col += len(cols)
    n_cols = col - 1
    _style_header(ws, g_row, n_cols, _HEADER_FILL, _HEADER_FONT)
    _style_header(ws, h_row, n_cols, _SUBHEAD_FILL, _SUBHEAD_FONT)

    # Sort by joint_score ascending; rows with no score go to the bottom.
    sorted_rows = sorted(srows,
                         key=lambda x: (x["joint_score"] is None, x["joint_score"] or 1e9))

    start_data = h_row + 1
    for i, sr in enumerate(sorted_rows):
        r_idx = start_data + i
        c = 1
        ws.cell(row=r_idx, column=c, value=i + 1); c += 1
        ws.cell(row=r_idx, column=c, value=sr["model"]); c += 1
        ws.cell(row=r_idx, column=c, value=sr["type"]); c += 1
        # Running
        ws.cell(row=r_idx, column=c, value=sr["run_mae_vae"]);   c += 1
        ws.cell(row=r_idx, column=c, value=sr["run_mae_novae"]); c += 1
        ws.cell(row=r_idx, column=c, value=sr["run_mae_fal"]);   c += 1
        ws.cell(row=r_idx, column=c, value=sr["imp_run"]);       c += 1
        ws.cell(row=r_idx, column=c, value=sr["run_r_vae"]);     c += 1
        ws.cell(row=r_idx, column=c, value=sr["run_rmse_vae"]);  c += 1
        # Walking
        ws.cell(row=r_idx, column=c, value=sr["wlk_mae_vae"]);   c += 1
        ws.cell(row=r_idx, column=c, value=sr["wlk_mae_novae"]); c += 1
        ws.cell(row=r_idx, column=c, value=sr["wlk_mae_fal"]);   c += 1
        ws.cell(row=r_idx, column=c, value=sr["imp_wlk"]);       c += 1
        ws.cell(row=r_idx, column=c, value=sr["wlk_r_vae"]);     c += 1
        ws.cell(row=r_idx, column=c, value=sr["wlk_rmse_vae"]);  c += 1
        # Walking GRF
        ws.cell(row=r_idx, column=c, value=sr["wgrf_mae_vae"]);   c += 1
        ws.cell(row=r_idx, column=c, value=sr["wgrf_mae_novae"]); c += 1
        ws.cell(row=r_idx, column=c, value=sr["wgrf_mae_fal"]);   c += 1
        ws.cell(row=r_idx, column=c, value=sr["wgrf_r_vae"]);     c += 1
        # Running GRF
        ws.cell(row=r_idx, column=c, value=sr["rgrf_mae_vae"]);   c += 1
        ws.cell(row=r_idx, column=c, value=sr["rgrf_mae_novae"]); c += 1
        ws.cell(row=r_idx, column=c, value=sr["rgrf_r_vae"]);     c += 1
        # Score
        ws.cell(row=r_idx, column=c, value=sr["joint_score"]);    c += 1
        # Verdict
        verdict_text = _verdict(sr)
        vc = ws.cell(row=r_idx, column=c, value=verdict_text); c += 1
        # Color the verdict cell
        v_fill = {
            "\u2713\u2713 strong":   'C6EFCE',
            "\u2713 partial":        'D9EAD3',
            "\u2248 mixed":          'FFEB84',
            "\u2248 tie":            'FFEB84',
            "\u2717 regression":     'F4CCCC',
            "?":                     'F2F2F2',
        }.get(verdict_text, 'F2F2F2')
        vc.fill = PatternFill('solid', fgColor=v_fill)
        vc.font = Font(bold=True, size=10)
        vc.alignment = Alignment(horizontal='center')

    end_data = start_data + len(sorted_rows) - 1

    # Number formats (skip Verdict text column)
    for col_idx in range(4, n_cols):
        for r in range(start_data, end_data + 1):
            cell = ws.cell(row=r, column=col_idx)
            cell.number_format = '0.00'
    # Column-by-column conditional formatting.
    # Column layout (1-indexed, 23 columns total):
    #   1=Rank 2=Model 3=Type
    #   Running:  4=MAE_VAE 5=MAE_noVAE 6=MAE_Fal 7=\u0394 8=R_VAE 9=RMSE_un
    #   Walking: 10=MAE_VAE 11=MAE_noVAE 12=MAE_Fal 13=\u0394 14=R_VAE 15=RMSE_un
    #   W-GRF:   16=MAE_VAE 17=MAE_noVAE 18=MAE_Fal 19=R_VAE
    #   R-GRF:   20=MAE_VAE 21=MAE_noVAE 22=R_VAE
    #   23=Joint_Score
    mae_cols   = [4, 5, 6, 9, 10, 11, 12, 15, 16, 17, 18, 20, 21]
    r_cols     = [8, 14, 19, 22]
    delta_cols = [7, 13]
    score_cols = [23]
    if end_data >= start_data:
        for col_idx in mae_cols + score_cols:
            rng = f"{get_column_letter(col_idx)}{start_data}:{get_column_letter(col_idx)}{end_data}"
            ws.conditional_formatting.add(rng, _MAE_SCALE)
        for col_idx in r_cols:
            rng = f"{get_column_letter(col_idx)}{start_data}:{get_column_letter(col_idx)}{end_data}"
            ws.conditional_formatting.add(rng, _R_SCALE)
        for col_idx in delta_cols:
            rng = f"{get_column_letter(col_idx)}{start_data}:{get_column_letter(col_idx)}{end_data}"
            ws.conditional_formatting.add(rng, _IMPROVE_SCALE)

    # Widths (24 cols total: 3 model + 6 run + 6 walk + 4 wgrf + 3 rgrf + 1 score + 1 verdict)
    widths = [6, 18, 14] + [11] * 6 + [11] * 6 + [11] * 4 + [11] * 3 + [11, 14]
    _set_widths(ws, widths)
    ws.freeze_panes = ws.cell(row=start_data, column=4)


def _write_compare_by_input(wb, srows):
    """Pivot: rows = input feature (type), columns = model group, for each metric.

    Makes the question "for input X, does model_epoch100 or model_nll perform better?" trivial.
    """
    ws = wb.create_sheet("Compare by Input")
    ws.cell(row=1, column=1,
            value="Input feature \u00d7 model-group pivot \u2014 which training variant works best per input?"
            ).font = _TITLE_FONT
    ws.cell(row=2, column=1,
            value="For each input feature (type), MAE and Joint Score are shown side-by-side for every model group. "
                  "\u0394 columns subtract the better value from the worse \u2014 absolute gap in degrees / BW. "
                  "Bold = better of the pair."
            ).font = _NOTE_FONT

    # Discover model groups & input features in stable order.
    groups_seen, types_seen = [], []
    by_key = {}
    for s in srows:
        if s["model"] not in groups_seen: groups_seen.append(s["model"])
        if s["type"]  not in types_seen:  types_seen.append(s["type"])
        by_key[(s["model"], s["type"])] = s

    # Decide a sensible type ordering: by best score across groups (lowest first).
    def _best_score_for_type(t):
        scores = [by_key[(g, t)].get("joint_score") for g in groups_seen
                  if (g, t) in by_key and by_key[(g, t)].get("joint_score") is not None]
        return min(scores) if scores else 1e9
    types_seen.sort(key=_best_score_for_type)

    metrics = [
        ("Joint Score \u2193",   "joint_score", '0.00'),
        ("Run MAE (\u00b0) \u2193",  "run_mae_vae", '0.00'),
        ("Walk MAE (\u00b0) \u2193", "wlk_mae_vae", '0.00'),
        ("Walk GRF MAE (BW) \u2193", "wgrf_mae_vae", '0.000'),
    ]

    # Header layout: row3 = group title (per metric block), row4 = subheaders.
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=2 + len(metrics) * (len(groups_seen) + 1))
    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=2 + len(metrics) * (len(groups_seen) + 1))
    g_row, h_row = 4, 5
    ws.cell(row=g_row, column=1, value="Input feature")
    ws.merge_cells(start_row=g_row, start_column=1, end_row=h_row, end_column=1)
    ws.cell(row=g_row, column=2, value="Best of pair")
    ws.merge_cells(start_row=g_row, start_column=2, end_row=h_row, end_column=2)

    # For each metric block: (n groups + 1 \u0394 column).
    block_w = len(groups_seen) + 1
    block_starts = []
    for i, (mname, _, _) in enumerate(metrics):
        c0 = 3 + i * block_w
        ws.cell(row=g_row, column=c0, value=mname)
        ws.merge_cells(start_row=g_row, start_column=c0, end_row=g_row, end_column=c0 + block_w - 1)
        for j, gname in enumerate(groups_seen):
            ws.cell(row=h_row, column=c0 + j, value=gname)
        ws.cell(row=h_row, column=c0 + len(groups_seen), value="\u0394 (gap)")
        block_starts.append(c0)
    n_cols = 2 + len(metrics) * block_w
    _style_header(ws, g_row, n_cols, _HEADER_FILL, _HEADER_FONT)
    _style_header(ws, h_row, n_cols, _SUBHEAD_FILL, _SUBHEAD_FONT)

    start_data = h_row + 1
    bold = Font(bold=True, size=10)
    for ri, t in enumerate(types_seen):
        r = start_data + ri
        ws.cell(row=r, column=1, value=t)

        # Compute the "best group of pair" using joint score.
        best_group_label = None
        best_score = None
        for g in groups_seen:
            sr = by_key.get((g, t))
            if sr and sr.get("joint_score") is not None:
                if best_score is None or sr["joint_score"] < best_score:
                    best_score, best_group_label = sr["joint_score"], g
        ws.cell(row=r, column=2, value=best_group_label or "n/a")
        ws.cell(row=r, column=2).font = bold

        for i, (_, key, fmt) in enumerate(metrics):
            c0 = block_starts[i]
            vals = []
            for j, g in enumerate(groups_seen):
                sr = by_key.get((g, t))
                v = sr.get(key) if sr else None
                cell = ws.cell(row=r, column=c0 + j, value=v if v is not None else None)
                cell.number_format = fmt
                vals.append((g, v, cell))
            numeric = [(g, v, c) for (g, v, c) in vals if v is not None]
            if len(numeric) >= 2:
                # bold the better (lower) cell
                best = min(numeric, key=lambda x: x[1])
                best[2].font = bold
                gap = max(numeric, key=lambda x: x[1])[1] - best[1]
                gap_cell = ws.cell(row=r, column=c0 + len(groups_seen), value=gap)
                gap_cell.number_format = fmt
            elif len(numeric) == 1:
                ws.cell(row=r, column=c0 + len(groups_seen), value=None)

    end_data = start_data + len(types_seen) - 1

    # Conditional formatting per metric block (each numeric column gets MAE scale; gap col too).
    if end_data >= start_data:
        for c0 in block_starts:
            for j in range(block_w):
                col_idx = c0 + j
                rng = f"{get_column_letter(col_idx)}{start_data}:{get_column_letter(col_idx)}{end_data}"
                ws.conditional_formatting.add(rng, _MAE_SCALE)

    _set_widths(ws, [16, 16] + [13] * (n_cols - 2))
    ws.freeze_panes = ws.cell(row=start_data, column=3)


def _write_joint_details(wb, results, mode):
    """mode = 'running' or 'walking'."""
    title = "Joint Details (Running)" if mode == "running" else "Joint Details (Walking)"
    key   = "running_joints" if mode == "running" else "walking_joints"
    ws = wb.create_sheet(title)

    ws.cell(row=1, column=1, value=f"{title} \u2014 per-joint MAE / R / unaligned RMSE").font = _TITLE_FONT
    ws.cell(row=2, column=1,
            value="Aligned MAE & R use FFT phase shift; RMSE_un is unaligned (timing error included)."
            ).font = _NOTE_FONT
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=20)
    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=20)

    g_row, h_row = 4, 5
    joints = ["Hip Flexion", "Knee Angle", "Ankle Angle"] if mode == "running" else ["Hip Flexion", "Knee Flexion", "Ankle Plantarflexion"]
    metrics_per_joint = ["MAE VAE", "MAE noVAE", "MAE Falisse", "R VAE", "RMSE_un VAE"]

    ws.cell(row=g_row, column=1, value="Model")
    ws.cell(row=g_row, column=2, value="Type")
    ws.merge_cells(start_row=g_row, start_column=1, end_row=h_row, end_column=1)
    ws.merge_cells(start_row=g_row, start_column=2, end_row=h_row, end_column=2)
    col = 3
    for jn in joints:
        ws.cell(row=g_row, column=col, value=jn)
        ws.merge_cells(start_row=g_row, start_column=col, end_row=g_row, end_column=col + len(metrics_per_joint) - 1)
        for j, mn in enumerate(metrics_per_joint):
            ws.cell(row=h_row, column=col + j, value=mn)
        col += len(metrics_per_joint)
    n_cols = col - 1
    _style_header(ws, g_row, n_cols, _HEADER_FILL, _HEADER_FONT)
    _style_header(ws, h_row, n_cols, _SUBHEAD_FILL, _SUBHEAD_FONT)

    start_data = h_row + 1
    r_idx = start_data
    for r in results:
        d = r.get(key)
        if not d or not d.get("per_joint"):
            continue
        ws.cell(row=r_idx, column=1, value=r["model"])
        ws.cell(row=r_idx, column=2, value=r["type"])
        c = 3
        for pj in d["per_joint"]:
            for v in (pj["mae_vae"], pj["mae_novae"], pj["mae_fal"],
                      pj["r_vae"], pj.get("rmse_unaligned_vae")):
                ws.cell(row=r_idx, column=c,
                        value=float(v) if v is not None else None).number_format = '0.00'
                c += 1
        r_idx += 1
    end_data = r_idx - 1

    # Conditional formatting: MAE / RMSE columns red-high, R columns green-high.
    if end_data >= start_data:
        for joint_i, _ in enumerate(joints):
            base = 3 + joint_i * len(metrics_per_joint)
            for off in (0, 1, 2, 4):  # MAE_VAE, MAE_noVAE, MAE_Fal, RMSE_un (column offsets)
                rng = f"{get_column_letter(base + off)}{start_data}:{get_column_letter(base + off)}{end_data}"
                ws.conditional_formatting.add(rng, _MAE_SCALE)
            r_col = base + 3
            rng = f"{get_column_letter(r_col)}{start_data}:{get_column_letter(r_col)}{end_data}"
            ws.conditional_formatting.add(rng, _R_SCALE)

    _set_widths(ws, [16, 12] + [11] * (n_cols - 2))
    ws.freeze_panes = ws.cell(row=start_data, column=3)


def _write_grf_details(wb, results):
    ws = wb.create_sheet("GRF Details")
    ws.cell(row=1, column=1, value="Ground Reaction Force \u2014 per-component metrics (BW)").font = _TITLE_FONT
    ws.cell(row=2, column=1,
            value="Walking compares to Winter; Running compares to Falisse2019 (no Winter running ref)."
            ).font = _NOTE_FONT
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=18)
    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=18)

    g_row, h_row = 4, 5
    sections = [
        ("Walking Vertical (vs Winter)", "walking_grf", "Vertical GRF",   ["MAE VAE", "R VAE", "MAE NoVAE", "R NoVAE", "MAE Falisse", "R Falisse"]),
        ("Walking Fore-Aft (vs Winter)", "walking_grf", "Fore-Aft GRF",   ["MAE VAE", "R VAE", "MAE NoVAE", "R NoVAE", "MAE Falisse", "R Falisse"]),
        ("Running Vertical (vs Falisse2019)", "running_grf", "Vertical GRF", ["MAE VAE vs Falisse", "R VAE vs Falisse", "MAE NoVAE vs Falisse", "R NoVAE vs Falisse"]),
        ("Running Fore-Aft (vs Falisse2019)", "running_grf", "Fore-Aft GRF", ["MAE VAE vs Falisse", "R VAE vs Falisse", "MAE NoVAE vs Falisse", "R NoVAE vs Falisse"]),
    ]
    ws.cell(row=g_row, column=1, value="Model")
    ws.cell(row=g_row, column=2, value="Type")
    ws.merge_cells(start_row=g_row, start_column=1, end_row=h_row, end_column=1)
    ws.merge_cells(start_row=g_row, start_column=2, end_row=h_row, end_column=2)
    col = 3
    section_ranges = []
    for sname, _, _, mkeys in sections:
        ws.cell(row=g_row, column=col, value=sname)
        ws.merge_cells(start_row=g_row, start_column=col, end_row=g_row, end_column=col + len(mkeys) - 1)
        for j, mn in enumerate(mkeys):
            short = mn.replace(" vs Falisse", "").replace(" Falisse", " Fal")
            ws.cell(row=h_row, column=col + j, value=short)
        section_ranges.append((col, len(mkeys), mkeys))
        col += len(mkeys)
    n_cols = col - 1
    _style_header(ws, g_row, n_cols, _HEADER_FILL, _HEADER_FONT)
    _style_header(ws, h_row, n_cols, _SUBHEAD_FILL, _SUBHEAD_FONT)

    start_data = h_row + 1
    r_idx = start_data
    for r in results:
        wg = (r.get("walking_grf") or {}).get("metrics", {})
        rg = (r.get("running_grf") or {}).get("metrics", {})
        if not wg and not rg:
            continue
        ws.cell(row=r_idx, column=1, value=r["model"])
        ws.cell(row=r_idx, column=2, value=r["type"])
        c = 3
        for sname, kkey, label, mkeys in sections:
            src = (wg if kkey == "walking_grf" else rg).get(label, {})
            for mk in mkeys:
                v = src.get(mk)
                ws.cell(row=r_idx, column=c,
                        value=float(v) if v is not None else None).number_format = '0.000'
                c += 1
        r_idx += 1
    end_data = r_idx - 1

    if end_data >= start_data:
        for col_start, count, mkeys in section_ranges:
            for j, mk in enumerate(mkeys):
                rng = f"{get_column_letter(col_start + j)}{start_data}:{get_column_letter(col_start + j)}{end_data}"
                if mk.startswith("MAE"):
                    ws.conditional_formatting.add(rng, _MAE_SCALE)
                else:
                    ws.conditional_formatting.add(rng, _R_SCALE)

    _set_widths(ws, [16, 12] + [12] * (n_cols - 2))
    ws.freeze_panes = ws.cell(row=start_data, column=3)


def _write_plots_grid(wb, results, srows, tmp_files):
    ws = wb.create_sheet("Plots")
    ws.cell(row=1, column=1,
            value="All plots side-by-side (Running joints | Walking joints | Running GRF | Walking GRF). "
                  "Sorted by Joint Score \u2014 best on top."
            ).font = _TITLE_FONT
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=8)

    # Header row.
    headers = ["Rank", "Model", "Type", "Score", "Running Joints", "Walking Joints", "Running GRF", "Walking GRF"]
    for ci, h in enumerate(headers, 1):
        ws.cell(row=3, column=ci, value=h)
    _style_header(ws, 3, len(headers))

    plot_w, plot_h = 320, 220
    row_h = 175
    label_widths = [6, 16, 12, 9]
    plot_widths = [plot_w / 7] * 4
    _set_widths(ws, label_widths + plot_widths)

    # Sort results by joint_score (matching Leaderboard ordering).
    score_by_key = {(s["model"], s["type"]): s["joint_score"] for s in srows}
    ordered = sorted(results,
                     key=lambda r: (score_by_key.get((r["model"], r["type"])) is None,
                                    score_by_key.get((r["model"], r["type"])) or 1e9))

    r_idx = 4
    for rank, r in enumerate(ordered, 1):
        score = score_by_key.get((r["model"], r["type"]))
        ws.cell(row=r_idx, column=1, value=rank)
        ws.cell(row=r_idx, column=2, value=r["model"])
        ws.cell(row=r_idx, column=3, value=r["type"])
        c4 = ws.cell(row=r_idx, column=4, value=score)
        c4.number_format = '0.00'
        for col, key in [(5, "running_joints"), (6, "walking_joints"),
                         (7, "running_grf"),    (8, "walking_grf")]:
            d = r.get(key)
            if d and d.get("plot_png"):
                _add_plot(ws, d["plot_png"], col, r_idx, plot_w, plot_h, tmp_files)
        ws.row_dimensions[r_idx].height = row_h
        r_idx += 1
    ws.freeze_panes = ws.cell(row=4, column=5)


def _write_methodology(wb):
    ws = wb.create_sheet("Methodology")
    ws.column_dimensions['A'].width = 110
    ws.cell(row=1, column=1, value="Methodology & Caveats").font = _TITLE_FONT
    text = [
        "",
        "Sheets",
        "  Leaderboard:    one row per simulation, sorted by Joint Score (mean of running + walking MAE in degrees).",
        "                  Color scales: green = good (low MAE / high R), red = bad. \u0394 vs noVAE > 0 means VAE beat noVAE.",
        "  Joint Details:  per-joint MAE_aligned / MAE_noVAE / MAE_Falisse / R / RMSE_unaligned for each model.",
        "  GRF Details:    per-component (Vertical, Fore-Aft) GRF metrics for walking (vs Winter) and running (vs Falisse).",
        "  Plots:          all four plots per simulation laid out side-by-side for visual comparison.",
        "  Raw:            legacy long-format table (one row per metric) for pivot-table workflows.",
        "",
        "Metrics",
        "  MAE VAE / NoVAE / Falisse (\u00b0 or BW): mean absolute error vs the reference, AFTER FFT phase",
        "                  alignment of each curve to the reference. Lower = closer to reference.",
        "  R VAE:          Pearson correlation after FFT alignment. UPWARD-BIASED because the FFT picks the",
        "                  best phase shift before correlation. Use this for shape similarity only.",
        "  RMSE_un VAE:    RMSE without phase alignment. Includes timing error. Less biased; use this for",
        "                  honest model comparison.",
        "  \u0394 vs noVAE:    MAE_noVAE \u2212 MAE_VAE. Positive = VAE prior helps; negative = VAE makes it worse.",
        "  Joint Score:    mean of running and walking aligned MAE_VAE in degrees. Lower is better.",
        "",
        "References",
        f"  Walking joints:  Winter normal walk mean+std, 50 samples linearly upsampled to 100.",
        f"  Walking GRF:     Winter mean+std for vertical & fore-aft (no lateral reference).",
        f"  Running joints:  IK_average_running_HGC.mat (Fukuchi-derived, 100 samples). No std band stored",
        "                   consistently with this mean, so the band is zero.",
        f"  Running GRF:     Falisse2019 only (no Winter running reference exists).",
        f"  Falisse2019:     {FALISSE_RUN_SPEED} (running) and {FALISSE_WALK_SPEED} (walking). Available speeds",
        "                   in Falisse2019_results.mat: Speed_073 \u2026 Speed_273 (0.73\u20132.73 m/s, 0.1 m/s steps).",
        "                   Change FALISSE_RUN_SPEED / FALISSE_WALK_SPEED at the top of auto_evaluate.py to",
        "                   match your simulation speed.",
        "",
        "Caveats",
        "  - The noVAE baseline is a single hard-coded run, not a population. Treat it as one sample.",
        "  - All curves are circularly phase-shifted to maximise FFT cross correlation with the reference's",
        "    hip flexion. This shift is then applied to all joints (joint-level alignment is intentional",
        "    so phase relationships between hip/knee/ankle are preserved).",
        "  - Falisse2019 raw absolute values are used; previously the script mean-centered Falisse to the",
        "    reference, which was unfair to VAE/noVAE. Set NORMALISE_FALISSE_MEAN=True at the top of the",
        "    script to restore the legacy behaviour.",
        "  - Sim half-cycle has N=50 nodes (sym=1). Full cycle is hstack(R, L) = 100 samples in 1% steps.",
        "    A length assertion fires if N changes; you would need to revisit the slicing logic.",
    ]
    for i, line in enumerate(text):
        c = ws.cell(row=2 + i, column=1, value=line)
        if line and not line.startswith("  "):
            c.font = Font(bold=True, size=11, color='1F4E78')


def _write_raw(wb, results):
    """Legacy long-format sheet for pivot-table users."""
    ws = wb.create_sheet("Raw")
    headers = ["Model", "Type", "Category", "Metric", "Value"]
    for ci, h in enumerate(headers, 1):
        ws.cell(row=1, column=ci, value=h)
    _style_header(ws, 1, len(headers))

    row_idx = 2
    for r in results:
        model, mtype = r["model"], r["type"]

        def _emit(category, metric, value):
            nonlocal row_idx
            ws.cell(row=row_idx, column=1, value=model)
            ws.cell(row=row_idx, column=2, value=mtype)
            ws.cell(row=row_idx, column=3, value=category)
            ws.cell(row=row_idx, column=4, value=metric)
            try:
                ws.cell(row=row_idx, column=5, value=round(float(value), 4))
            except (TypeError, ValueError):
                ws.cell(row=row_idx, column=5, value=value)
            row_idx += 1

        for mode_key, mode_label in [("running_joints", "Running"), ("walking_joints", "Walking")]:
            d = r.get(mode_key)
            if not d:
                continue
            for pj in d.get("per_joint", []):
                cat = f"{mode_label} - {pj['joint']}"
                _emit(cat, "MAE VAE",     pj["mae_vae"])
                _emit(cat, "MAE NoVAE",   pj["mae_novae"])
                _emit(cat, "MAE Falisse", pj["mae_fal"])
                _emit(cat, "R VAE",       pj["r_vae"])
                _emit(cat, "R NoVAE",     pj["r_novae"])
                _emit(cat, "R Falisse",   pj["r_fal"])
                if "rmse_unaligned_vae" in pj:
                    _emit(cat, "RMSE_un VAE",     pj["rmse_unaligned_vae"])
                    _emit(cat, "RMSE_un NoVAE",   pj["rmse_unaligned_novae"])
                    _emit(cat, "RMSE_un Falisse", pj["rmse_unaligned_fal"])
            for mk, mv in (d.get("metrics") or {}).items():
                _emit(f"{mode_label} - Overall", mk, mv)
            _emit(f"{mode_label} - Diagnostics", "diag", d.get("diag", ""))

        for grf_key, grf_label in [("walking_grf", "Walking GRF"), ("running_grf", "Running GRF")]:
            g = r.get(grf_key)
            if not g:
                continue
            for label, mets in (g.get("metrics") or {}).items():
                cat = f"{grf_label} - {label}"
                for mk, mv in mets.items():
                    _emit(cat, mk, mv)
            _emit(f"{grf_label} - Diagnostics", "diag", g.get("diag", ""))

    _set_widths(ws, [18, 14, 32, 24, 14])


def _write_strategy_comparison(wb, multi_run, multi_walk, tmp_files):
    """One row per model-type showing all strategies overlaid on the same plot."""
    if not multi_run and not multi_walk:
        return
    ws = wb.create_sheet("Strategy Comparison")
    ws.cell(row=1, column=1,
            value="Strategy Comparison \u2014 all VAE strategies overlaid per input type. "
                  "Black dotted = noVAE baseline; Red = Falisse2019; Gray band = reference."
            ).font = _TITLE_FONT
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=3)

    for ci, h in enumerate(["Input Type", "Running (all strategies)", "Walking (all strategies)"], 1):
        ws.cell(row=3, column=ci, value=h)
    _style_header(ws, 3, 3)

    plot_w, plot_h = 400, 280
    _set_widths(ws, [16, int(plot_w / 7), int(plot_w / 7)])

    model_types = sorted(set(list(multi_run.keys()) + list(multi_walk.keys())))
    r_idx = 4
    for mtype in model_types:
        ws.cell(row=r_idx, column=1, value=mtype)
        rrun  = multi_run.get(mtype)
        rwalk = multi_walk.get(mtype)
        if rrun and rrun.get('plot_png'):
            _add_plot(ws, rrun['plot_png'], 2, r_idx, plot_w, plot_h, tmp_files)
        if rwalk and rwalk.get('plot_png'):
            _add_plot(ws, rwalk['plot_png'], 3, r_idx, plot_w, plot_h, tmp_files)
        ws.row_dimensions[r_idx].height = 210
        r_idx += 1
    ws.freeze_panes = ws.cell(row=4, column=2)


def write_output_excel(results, output_path, multi_run=None, multi_walk=None):
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    tmp_files = []

    srows = _build_summary_rows(results)
    _write_leaderboard(wb, srows)
    _write_compare_by_input(wb, srows)
    if multi_run or multi_walk:
        _write_strategy_comparison(wb, multi_run or {}, multi_walk or {}, tmp_files)
    _write_joint_details(wb, results, "running")
    _write_joint_details(wb, results, "walking")
    _write_grf_details(wb, results)
    _write_plots_grid(wb, results, srows, tmp_files)
    _write_methodology(wb)
    _write_raw(wb, results)

    wb.save(output_path)
    print(f"\nSaved {output_path}")
    for f in tmp_files:
        try:
            os.unlink(f)
        except OSError:
            pass


# ── Save plots as PNGs ──
def save_plots(results, plot_dir):
    os.makedirs(plot_dir, exist_ok=True)
    saved = []
    for r in results:
        model = r["model"]
        mtype = r["type"]
        model_dir = os.path.join(plot_dir, model)
        os.makedirs(model_dir, exist_ok=True)

        type_dir = os.path.join(model_dir, mtype)
        os.makedirs(type_dir, exist_ok=True)

        for key, prefix in [("running_joints", "running_joints"),
                            ("walking_joints", "walking_joints"),
                            ("running_grf", "running_GRF"),
                            ("walking_grf", "walking_GRF")]:
            if r.get(key):
                fpath = os.path.join(type_dir, f"{prefix}.png")
                with open(fpath, 'wb') as f:
                    f.write(r[key]["plot_png"])
                saved.append(fpath)

    print(f"\nSaved {len(saved)} PNG files to {plot_dir}/")
    for s in saved:
        rel = os.path.relpath(s, plot_dir)
        print(f"  {rel}")
    return saved


# ── MATLAB GRF extraction ──
REPO_DIR = os.path.dirname(EVAL_DIR)
EXTRACT_SCRIPT = os.path.join(REPO_DIR, 'scripts', 'extract_all_GRF.m')


def run_matlab_grf_extraction():
    """Call MATLAB to extract per-model GRF files into grf_per_model/."""
    if not os.path.exists(EXTRACT_SCRIPT):
        print(f"ERROR: MATLAB script not found: {EXTRACT_SCRIPT}")
        return False
    print("=== Running MATLAB GRF extraction (this may take a few minutes) ===")
    cmd = [
        'matlab', '-batch',
        f"run('{EXTRACT_SCRIPT}')"
    ]
    try:
        proc = subprocess.run(cmd, cwd=os.path.join(REPO_DIR, 'scripts'),
                              capture_output=True, text=True, timeout=600)
        print(proc.stdout[-2000:] if len(proc.stdout) > 2000 else proc.stdout)
        if proc.returncode != 0:
            print(f"MATLAB stderr:\n{proc.stderr[-1000:]}")
            return False
        print("=== MATLAB GRF extraction complete ===\n")
        return True
    except FileNotFoundError:
        print("ERROR: MATLAB not found on PATH.")
        return False
    except subprocess.TimeoutExpired:
        print("ERROR: MATLAB GRF extraction timed out (10 min).")
        return False


def _grf_dir_has_data():
    """Check if grf_per_model/ exists and has .mat files."""
    if not os.path.isdir(GRF_DIR):
        return False
    return any(f.endswith('.mat') for f in os.listdir(GRF_DIR))


# ── Main ──
def main():
    # ── Output paths (single folder, overwrite-safe) ──
    # All outputs go to OUTPUT_DIR (set at the top of this file).
    # Existing files are simply overwritten so old runs never accumulate.
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_xlsx = os.path.join(OUTPUT_DIR, 'EvaluationResults.xlsx')
    plot_dir    = os.path.join(OUTPUT_DIR, 'plots')

    # ── GRF extraction ──
    # GRF files live in evaluation/grf_per_model/ and are produced by the
    # MATLAB script extract_all_GRF.m.  They are NOT re-extracted automatically
    # on every run — this avoids a slow MATLAB call when joint trajectories
    # change but GRF source files have not.
    #
    # To force re-extraction pass  --recompute-grf  (or  -g) on the command line:
    #   python auto_evaluate.py --recompute-grf
    # This deletes the existing grf_per_model/ folder and re-runs MATLAB.
    force_grf = '--recompute-grf' in sys.argv or '-g' in sys.argv
    if force_grf:
        print("--recompute-grf: wiping old GRF data and re-extracting...\n")
        shutil.rmtree(GRF_DIR, ignore_errors=True)

    if not _grf_dir_has_data():
        print("Per-model GRF data not found. Attempting MATLAB extraction...\n")
        run_matlab_grf_extraction()
        if not _grf_dir_has_data():
            print("WARNING: GRF extraction did not produce data. GRF plots will be skipped.\n")

    print("Discovering models from METHOD_DIRS...")
    entries = discover_entries()
    print(f"\nFound {len(entries)} (method, type) pairs to evaluate.\n")

    results = []
    for e in entries:
        model = e["model"]
        mtype = e["type"]
        print(f"=== Evaluating: {model} / {mtype} (input name: {e['name']}) ===")
        result = {"model": model, "type": mtype, "name": e["name"]}

        if e["run_path"]:
            print(f"  Running joints: {e['run_path']}")
            try:
                result["running_joints"] = eval_running_joints(e["run_path"])
                print(f"    Done. MAE VAE={result['running_joints']['metrics']['MAE with prior']:.2f}")
            except Exception as ex:
                print(f"    ERROR: {ex}")

            # Per-model running GRF
            try:
                rg = eval_running_grf(model, mtype)
                if rg:
                    result["running_grf"] = rg
                    print(f"  Running GRF: Done.")
                else:
                    print(f"  Running GRF: no data (run extract_all_GRF.m)")
            except Exception as ex:
                print(f"  Running GRF ERROR: {ex}")

        if e["walk_path"]:
            print(f"  Walking joints: {e['walk_path']}")
            try:
                result["walking_joints"] = eval_walking_joints(e["walk_path"])
                print(f"    Done. MAE VAE={result['walking_joints']['metrics']['MAE with prior']:.2f}")
            except Exception as ex:
                print(f"    ERROR: {ex}")

            # Per-model walking GRF
            try:
                wg = eval_walking_grf(model, mtype)
                if wg:
                    result["walking_grf"] = wg
                    print(f"  Walking GRF: Done.")
                else:
                    print(f"  Walking GRF: no data (run extract_all_GRF.m)")
            except Exception as ex:
                print(f"  Walking GRF ERROR: {ex}")

        results.append(result)

    # Multi-strategy comparison: group by input type, overlay all strategies per type
    by_type_run  = defaultdict(list)
    by_type_walk = defaultdict(list)
    for e, r in zip(entries, results):
        if e.get('run_path'):
            by_type_run[r['type']].append((r['model'], e['run_path']))
        if e.get('walk_path'):
            by_type_walk[r['type']].append((r['model'], e['walk_path']))

    multi_run, multi_walk = {}, {}
    for mtype, strats in by_type_run.items():
        if len(strats) > 1:
            print(f"\n  Multi-strategy running comparison: {mtype} ({len(strats)} strategies)")
            try:
                multi_run[mtype] = eval_running_joints_multi(strats)
            except Exception as ex:
                print(f"    ERROR: {ex}")
    for mtype, strats in by_type_walk.items():
        if len(strats) > 1:
            print(f"\n  Multi-strategy walking comparison: {mtype} ({len(strats)} strategies)")
            try:
                multi_walk[mtype] = eval_walking_joints_multi(strats)
            except Exception as ex:
                print(f"    ERROR: {ex}")

    write_output_excel(results, output_xlsx, multi_run=multi_run, multi_walk=multi_walk)
    save_plots(results, plot_dir)
    print("Done!")


if __name__ == "__main__":
    main()
