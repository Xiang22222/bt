import io
import os
import pickle
from typing import Dict, List, Tuple

import numpy as np
import torch

from src.vaetrainer import BiomechPriorVAE


class CPUUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'torch.storage' and name == '_load_from_bytes':
            return lambda b: torch.load(io.BytesIO(b), map_location='cpu', weights_only=False)
        return super().find_class(module, name)


class VAEModelWrapper:
    def __init__(self, model_path, scaler_path, num_dofs=27, latent_dim=20,
                 hidden_dim=512, device='cpu', **kwargs):
        self.device = device
        self.num_dofs = num_dofs
        # Extract model_type from model_path: path/<model_type>/filename
        self.model_type = os.path.basename(os.path.dirname(model_path))

        self.mask = torch.zeros(91, dtype=torch.bool, device=device)
        if num_dofs == 27:
            self.mask[:27] = True
        elif num_dofs == 54:
            # Two valid 54-dim configs: q+qdot or q+M. Disambiguate via model_type.
            self.mask[:27] = True
            if self.model_type == 'q_qdot':
                self.mask[27:54] = True   # qdot block
            elif self.model_type == 'q_M':
                self.mask[-27:] = True    # tau (M) block
            else:
                raise ValueError(
                    f"num_dofs=54 requires model_type in {{'q_qdot','q_M'}}, got {self.model_type!r}")
        elif num_dofs == 31:                 # q+F
            self.mask[:27] = True
            self.mask[54:58] = True
        elif num_dofs == 58:                 # q+qdot+F
            self.mask[:54] = True
            self.mask[54:58] = True
        elif num_dofs == 56:                 # q+qdot+M_ankle
            self.mask[:27] = True
            self.mask[27:54] = True
            self.mask[58 + 10] = True        # right ankle
            self.mask[58 + 17] = True        # left  ankle
        elif num_dofs == 29:                 # q+M_ankle
            self.mask[:27] = True
            self.mask[58 + 10] = True
            self.mask[58 + 17] = True
        elif num_dofs == 81:                 # q+qdot+M
            self.mask[:27] = True
            self.mask[27:54] = True
            self.mask[-27:] = True
        else:
            raise ValueError(f"Unsupported num_dofs: {num_dofs}")

        self.model = BiomechPriorVAE(num_dofs=num_dofs, latent_dim=latent_dim,
                                     hidden_dim=hidden_dim).to(device)
        ckpt = torch.load(model_path, map_location='cpu')
        state_dict = ckpt['model_state_dict'] if (isinstance(ckpt, dict) and 'model_state_dict' in ckpt) else ckpt
        self.model.load_state_dict(state_dict)
        self.model.eval()
        print(f"Successfully loaded VAE model from: {model_path}")

        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)
        print(f"Successfully loaded scaler from: {scaler_path}")
        if not (isinstance(self.scaler, dict) and 'mean_' in self.scaler and 'scale_' in self.scaler):
            raise ValueError("Scaler must be a dict with mean_/scale_")
        for k in ('mean_', 'scale_'):
            v = self.scaler[k]
            if isinstance(v, torch.Tensor):
                self.scaler[k] = v.to(device)
            else:
                self.scaler[k] = torch.tensor(v, dtype=torch.float32, device=device)
        if len(self.scaler['mean_']) != num_dofs:
            raise ValueError(
                f"Scaler expects {len(self.scaler['mean_'])} features, "
                f"but VAE is configured for {num_dofs}")

        invrms_path = os.path.join(os.path.dirname(model_path), f"invrms_{num_dofs}.pkl")
        if not os.path.exists(invrms_path):
            raise FileNotFoundError(
                f"Strategy 2 weight file not found: {invrms_path}\n"
                f"Run: python scripts/compute_invrms_weights.py "
                f"--model_type {self.model_type} --folder <vaemodel_folder>")
        with open(invrms_path, 'rb') as f:
            invrms = pickle.load(f)
        if invrms.get('num_dofs') != num_dofs:
            raise ValueError(
                f"invrms file num_dofs={invrms.get('num_dofs')} != configured {num_dofs}")

        layout: List[Tuple[str, int, int]] = invrms['layout']
        rms_group: Dict[str, float] = invrms['rms_group']
        self.result_scale = torch.ones(num_dofs, dtype=torch.float32, device=device)
        msg_parts = []
        for gname, start, end in layout:
            rms = rms_group[gname]
            if rms <= 0 or not np.isfinite(rms):
                raise ValueError(f"Bad rms for group {gname}: {rms}")
            w = 1.0 / rms
            self.result_scale[start:end] = w
            msg_parts.append(f"{gname}=[{start}:{end}] w=1/{rms:.6f}={w:.4f}")
        print("Strategy 2 weights (raw 1/rms): " + "  ".join(msg_parts))

        # Raw 1/rms gives q an outsized weight (~20) because the VAE reconstructs q well;
        # dividing by (q_mean / Q_TARGET) preserves relative ratios between groups.
        Q_TARGET = 2.0
        q_group = next((g for g in layout if g[0] == 'q'), None)
        if q_group is not None:
            q_mean = float(self.result_scale[q_group[1]:q_group[2]].mean())
            if q_mean > 0:
                self.result_scale = self.result_scale * (Q_TARGET / q_mean)
                print(f"Anchored q->{Q_TARGET} (scaled by {Q_TARGET/q_mean:.4f}) final weights: "
                      + "  ".join(f"{g}=[{s}:{e}] w={self.result_scale[s].item():.4f}"
                                  for g, s, e in layout))

    def _preprocess(self, joint_angles_subset):
        if len(joint_angles_subset) != self.num_dofs:
            raise ValueError(f"Expected {self.num_dofs} joint angles, got {len(joint_angles_subset)}")
        x = torch.tensor(joint_angles_subset, dtype=torch.float32, device=self.device)
        x = (x - self.scaler['mean_']) / self.scaler['scale_']
        return x.cpu().numpy()

    def _preprocess_torch(self, t):
        return (t - self.scaler['mean_']) / self.scaler['scale_']

    def _postprocess(self, joint_angles_subset):
        x = torch.tensor(joint_angles_subset, dtype=torch.float32, device=self.device)
        return (x * self.scaler['scale_'] + self.scaler['mean_']).cpu().numpy()

    def _postprocess_torch(self, t):
        return t * self.scaler['scale_'] + self.scaler['mean_']

    def reconstruct(self, joint_angles, getgrad=False):
        ndim = len(joint_angles.shape)
        joint_angles = torch.from_numpy(joint_angles).to(dtype=torch.float32, device=self.device)
        if getgrad:
            joint_angles.requires_grad_(True)
        subset_joints = joint_angles.unsqueeze(0) if ndim == 1 else joint_angles

        Fxr, Fyr, Fzr, Fxl, Fyl, Fzl = subset_joints[:, 54:102].split(8, dim=1)
        F_vec = torch.concatenate([
            Fyr.sum(dim=1, keepdim=True),
            torch.sqrt(Fxr.sum(dim=1, keepdim=True) ** 2 + Fzr.sum(dim=1, keepdim=True) ** 2 + 1e-8),
            Fyl.sum(dim=1, keepdim=True),
            torch.sqrt(Fxl.sum(dim=1, keepdim=True) ** 2 + Fzl.sum(dim=1, keepdim=True) ** 2 + 1e-8),
        ], dim=1)
        subset_joints = torch.cat([subset_joints[:, :54], F_vec, subset_joints[:, 102:]], dim=1)

        scaling = torch.ones_like(subset_joints)
        scaling[:, [5, 6, 12, 13]] = 0.0
        scaling[:, [3, 10]] = -1
        scaling[:, [5 + 27, 6 + 27, 12 + 27, 13 + 27]] = 0.0
        scaling[:, [3 + 27, 10 + 27]] = -1
        scaling[:, [-33 + 6 + 3, -33 + 6 + 10]] = -1
        scaling[:, [-27 + 13, -27 + 6]] = 0.0

        subset_joints = subset_joints * scaling
        subset_joints = subset_joints[:, self.mask]
        x = self._preprocess_torch(subset_joints)
        mu, _ = self.model.encode(x)
        recon_scaled = self.model.decode(mu).squeeze(0)
        recon_subset = self._postprocess_torch(recon_scaled)
        error = torch.mean(((subset_joints - recon_subset) * self.result_scale) ** 2)
        if not getgrad:
            return error.detach().cpu().numpy()
        error.backward(retain_graph=False)
        return joint_angles.grad.detach().cpu().numpy()

    def reconstruct_withgrad(self, joint_angles):
        return self.reconstruct(joint_angles, getgrad=True)


_vae_instance = None


def initialize_vae(model_path, scaler_path, num_dofs=27, latent_dim=20, hidden_dim=512, device='cpu'):
    global _vae_instance
    try:
        _vae_instance = VAEModelWrapper(
            model_path=model_path, scaler_path=scaler_path, num_dofs=num_dofs,
            latent_dim=latent_dim, hidden_dim=hidden_dim, device=device)
        return True
    except Exception as e:
        print(f"Failed to initialize VAE (Strategy 2): {e}")
        return False


def reconstruct(joint_angles_np):
    global _vae_instance
    if _vae_instance is None:
        raise RuntimeError("VAE not initialized; call initialize_vae first")
    return _vae_instance.reconstruct(joint_angles_np.copy().T)


def reconstruct_withgrad(joint_angles_np):
    global _vae_instance
    if _vae_instance is None:
        raise RuntimeError("VAE not initialized; call initialize_vae first")
    return _vae_instance.reconstruct_withgrad(joint_angles_np.copy().T)
