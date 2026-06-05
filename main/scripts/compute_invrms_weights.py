#!/usr/bin/env python3
"""Compute per-group inverse-RMS residual weights for Strategy 2.

For a trained VAE checkpoint, this script:
  1. Loads the same training-data pipeline used in vaetrainer.py
  2. Runs forward passes over the training split
  3. Computes the RMS reconstruction residual for each feature group
     (q, qdot, F, M, M_ankle) in ORIGINAL physical units (de-scaled)
  4. Saves the result as <model_dir>/invrms_<num_dofs>.pkl

The inference wrapper src/vaemodel_invrms.py reads this file and sets
    result_scale[group_indices] = 1.0 / rms_group
so that on the training set every group contributes equally to the total
reconstruction error.

USAGE:
    python scripts/compute_invrms_weights.py --model_type q_qdot --folder model_epoch100
    # Optional: --device cuda, --batch_size 256, --train_split 0.8

For the full Strategy-2 run across all 8 configs:
    for t in q q_qdot q_M q_M_ankle F q_dot_F q_qdot_M_ankle q_qdot_M; do
        python scripts/compute_invrms_weights.py --model_type "$t" --folder model_epoch100
    done
"""

import argparse
import os
import pickle
import sys
from typing import Dict, List, Tuple

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

# Make src/ importable
_THIS = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_THIS)
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "src"))

from src.data.addBiomechanicsDataset import AddBiomechanicsDataset  # noqa: E402
from src.vaemodel import BiomechPriorVAE  # noqa: E402

# Match trainer's hard-coded path
ADDBIOMECH_PATH = "/home/public/data/AddBiomechanicsDataset/train/With_Arm/"

# Group label -> nominal feature count (must match trainer's concat order)
STATE_KEY_TO_GROUP: Dict[str, Tuple[str, int]] = {
    "pos":     ("q",       27),
    "vel":     ("qdot",    27),
    "force":   ("F",        4),
    "tau":     ("M",       27),
    "M_ankle": ("M_ankle",  2),
}


def _group_layout(state_keys: List[str]) -> List[Tuple[str, int, int]]:
    """Return list of (group_name, start, end) indices in the D-dim concat vector."""
    out, cur = [], 0
    for k in state_keys:
        if k not in STATE_KEY_TO_GROUP:
            raise KeyError(f"Unknown state key {k!r}; update STATE_KEY_TO_GROUP")
        gname, n = STATE_KEY_TO_GROUP[k]
        out.append((gname, cur, cur + n))
        cur += n
    return out


def _load_dataset(batch_size: int, train_split: float, seed: int = 42):
    dataset = AddBiomechanicsDataset(
        ADDBIOMECH_PATH,
        geometry_folder="",
        window_size=1,
        device="cpu",
    )
    train_size = int(train_split * len(dataset))
    val_size = len(dataset) - train_size
    gen = torch.Generator().manual_seed(seed)
    train_set, _ = random_split(dataset, [train_size, val_size], generator=gen)
    # NOTE: shuffle=False here because we just want a sweep of training samples;
    # the residual stats are invariant to ordering.
    return DataLoader(train_set, batch_size=batch_size, shuffle=False, num_workers=4)


def _load_scaler(scaler_path: str, device: torch.device) -> Dict[str, torch.Tensor]:
    with open(scaler_path, "rb") as f:
        s = pickle.load(f)
    if not (isinstance(s, dict) and "mean_" in s and "scale_" in s):
        raise ValueError(f"Scaler at {scaler_path} must be a dict with mean_/scale_")
    out = {}
    for k in ("mean_", "scale_"):
        v = s[k]
        v = v.cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
        out[k] = torch.tensor(v, dtype=torch.float32, device=device)
    return out


def compute_invrms(
    model_type: str,
    folder: str,
    device: str = "cpu",
    batch_size: int = 256,
    train_split: float = 0.8,
    latent_dim: int = 24,
    hidden_dim: int = 512,
    config_path: str = None,
):
    if config_path is None:
        config_path = os.path.join(_REPO, "configs", "vaetrainer.yaml")
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    num_dofs = cfg["model"]["num_dofs"][model_type]
    state_keys = cfg["model"]["state_keys"][model_type]
    layout = _group_layout(state_keys)
    expected_D = sum(end - start for _, start, end in layout)
    if expected_D != num_dofs:
        raise ValueError(
            f"state_keys {state_keys} -> {expected_D} features, but num_dofs={num_dofs}")

    model_dir = os.path.join(_REPO, "result", folder, model_type)
    if not os.path.isdir(model_dir):
        # Some configs (56/58/81) have loose root-level files
        model_dir = os.path.join(_REPO, "result", folder)
    model_path = os.path.join(model_dir, f"BiomechPriorVAE_best_{num_dofs}.pth")
    scaler_path = os.path.join(model_dir, f"scaler_{num_dofs}.pkl")
    out_path = os.path.join(model_dir, f"invrms_{num_dofs}.pkl")

    print(f"[Strategy 2] model_type={model_type}  D={num_dofs}  layout={layout}")
    print(f"  model:  {model_path}")
    print(f"  scaler: {scaler_path}")
    print(f"  out:    {out_path}")

    dev = torch.device(device)
    model = BiomechPriorVAE(num_dofs=num_dofs, latent_dim=latent_dim, hidden_dim=hidden_dim).to(dev)
    ckpt = torch.load(model_path, map_location=dev)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()
    scaler = _load_scaler(scaler_path, dev)

    loader = _load_dataset(batch_size=batch_size, train_split=train_split)

    # Accumulate sum of squared residuals per feature in ORIGINAL (un-scaled) space.
    sq_sum = torch.zeros(num_dofs, dtype=torch.float64, device=dev)
    n_samples = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc="Forward passes"):
            data, _, _, _ = batch
            x_orig = torch.concat([data[k] for k in state_keys], dim=-1).to(dev)  # (B, 1, D) or (B, D)
            x_orig = x_orig.reshape(-1, num_dofs).float()
            x_scaled = (x_orig - scaler["mean_"]) / scaler["scale_"]
            x_hat_scaled, _, _ = model(x_scaled)
            x_hat = x_hat_scaled * scaler["scale_"] + scaler["mean_"]
            sq_sum += ((x_orig - x_hat) ** 2).sum(dim=0).double()
            n_samples += x_orig.shape[0]

    if n_samples == 0:
        raise RuntimeError("No training samples processed; check dataset path/split")
    rms_per_feature = torch.sqrt(sq_sum / n_samples).cpu().numpy()  # (D,)

    # Per-group RMS = sqrt(mean(rms_per_feature[group]^2)) so that group means
    # the average squared residual across that group's features.
    rms_group: Dict[str, float] = {}
    for gname, start, end in layout:
        rms_group[gname] = float(np.sqrt(np.mean(rms_per_feature[start:end] ** 2)))

    payload = {
        "model_type": model_type,
        "num_dofs": num_dofs,
        "state_keys": state_keys,
        "layout": layout,                    # [(group, start, end), ...]
        "rms_per_feature": rms_per_feature,  # (D,)  in original units
        "rms_group": rms_group,              # {group: rms}
        "n_samples": n_samples,
        "weight_formula": "result_scale[group] = 1.0 / rms_group",
    }
    with open(out_path, "wb") as f:
        pickle.dump(payload, f)
    print(f"  saved {out_path}")
    print("  per-group RMS residuals:")
    for gname, rms in rms_group.items():
        w = 1.0 / rms if rms > 0 else float("nan")
        print(f"    {gname:8s}  rms={rms:.6f}  ->  w=1/rms={w:.4f}")
    return payload


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model_type", required=True,
                   choices=["q", "q_qdot", "q_qdot_M_ankle", "F", "q_dot_F",
                            "q_M_ankle", "q_M", "q_qdot_M"])
    p.add_argument("--folder", default="model_epoch100",
                   help="Folder under result/ that holds the checkpoint (default: model_epoch100)")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--train_split", type=float, default=0.8)
    p.add_argument("--latent_dim", type=int, default=24)
    p.add_argument("--hidden_dim", type=int, default=512)
    args = p.parse_args()
    compute_invrms(
        model_type=args.model_type,
        folder=args.folder,
        device=args.device,
        batch_size=args.batch_size,
        train_split=args.train_split,
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
    )


if __name__ == "__main__":
    main()
