import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pickle
import os
from src.vaetrainer import BiomechPriorVAE


class VAEModelWrapper:
    def __init__(self, model_path, scaler_path, num_dofs=27, latent_dim=20, hidden_dim=512, device='cpu'):
        self.device = device
        self.num_dofs = num_dofs
        # model_type is the parent directory name, e.g. result/model/q_qdot/checkpoint.pth -> 'q_qdot'
        self.model_type = os.path.basename(os.path.dirname(model_path))
        self.mask = torch.zeros(91, dtype=torch.bool, device=device)
        if num_dofs == 27:
            self.mask[:27] = True
        elif num_dofs == 54:
            # Two valid 54-dim configs: q+qdot or q+M. Disambiguate via model_type.
            self.mask[:27] = True
            if self.model_type == 'q_qdot':
                self.mask[27:54] = True
            elif self.model_type == 'q_M':
                self.mask[-27:] = True
            else:
                raise ValueError(
                    f"num_dofs=54 requires model_type in {{'q_qdot','q_M'}}, got {self.model_type!r}")
        elif num_dofs == 31:
            self.mask[:27] = True
            self.mask[54:58] = True
        elif num_dofs == 58:
            self.mask[:54] = True
            self.mask[54:58] = True
        elif num_dofs == 56:
            self.mask[:27] = True
            self.mask[27:54] = True
            self.mask[58+10] = True  # right ankle
            self.mask[58+17] = True  # left ankle
        elif num_dofs == 29:
            self.mask[:27] = True
            self.mask[58+10] = True  # right ankle
            self.mask[58+17] = True  # left ankle
        elif num_dofs == 81:
            self.mask[:27] = True
            self.mask[27:54] = True
            self.mask[-27:] = True
        else:
            raise ValueError(f"Unsupported num_dofs: {num_dofs}, only 27 or 54 are supported.")

        self.model = BiomechPriorVAE(
            num_dofs=num_dofs,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim
        ).to(device)
        # Force CPU loading to avoid CUDA deserialization issues
        checkpoint = torch.load(model_path, map_location='cpu')
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
        self.model.load_state_dict(state_dict)
        self.model.eval()
        print(f"Successfully loaded VAE model from: {model_path}")

        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)
        print(f"Successfully loaded scaler from: {scaler_path}")

        if isinstance(self.scaler, dict):
            if 'mean_' in self.scaler and 'scale_' in self.scaler:
                if isinstance(self.scaler['mean_'], torch.Tensor):
                    self.scaler['mean_'] = self.scaler['mean_'].to(device)
                    self.scaler['scale_'] = self.scaler['scale_'].to(device)
                else:
                    self.scaler['mean_'] = torch.tensor(self.scaler['mean_'], dtype=torch.float32, device=device)
                    self.scaler['scale_'] = torch.tensor(self.scaler['scale_'], dtype=torch.float32, device=device)
                print(f"Scaler expects {len(self.scaler['mean_'])} features")
                if len(self.scaler['mean_']) != num_dofs:
                    raise ValueError(f"Scaler expects {len(self.scaler['mean_'])} features, but VAE is configured for {num_dofs}")

                scale_array = self.scaler['scale_'].cpu().numpy() if isinstance(self.scaler['scale_'], torch.Tensor) else self.scaler['scale_']

                if num_dofs == 27:
                    scale_q = float(np.min(scale_array[:27]))
                    self.result_scale = torch.ones(27, dtype=torch.float32, device=device) * scale_q
                    print(f"Computed scale_q from scaler: {scale_q:.6f}")
                elif num_dofs == 54:
                    scale_q = float(np.min(scale_array[:27]))
                    self.result_scale = torch.ones(54, dtype=torch.float32, device=device)
                    self.result_scale[:27] = scale_q
                    if self.model_type == 'q_qdot':
                        scale_qdot = float(np.min(scale_array[27:54]))
                        self.result_scale[27:54] = scale_qdot
                        print(f"Computed scale_q: {scale_q:.6f}, scale_qdot: {scale_qdot:.6f}")
                    elif self.model_type == 'q_M':
                        scale_M = float(np.min(scale_array[-27:]))
                        self.result_scale[-27:] = scale_M
                        print(f"Computed scale_q: {scale_q:.6f}, scale_M: {scale_M:.6f}")
                elif num_dofs == 31:
                    scale_q = float(np.min(scale_array[:27]))
                    scale_F = float(np.min(scale_array[27:31]))
                    self.result_scale = torch.ones(31, dtype=torch.float32, device=device)
                    self.result_scale[:27] = scale_q
                    self.result_scale[27:31] = scale_F
                    print(f"Computed scale_q: {scale_q:.6f}, scale_F: {scale_F:.6f}")
                elif num_dofs == 58:
                    scale_q = float(np.min(scale_array[:27]))
                    scale_qdot = float(np.min(scale_array[27:54]))
                    scale_F = float(np.min(scale_array[54:58]))
                    self.result_scale = torch.ones(58, dtype=torch.float32, device=device)
                    self.result_scale[:27] = scale_q
                    self.result_scale[27:54] = scale_qdot
                    self.result_scale[54:58] = scale_F
                    print(f"Computed scale_q: {scale_q:.6f}, scale_qdot: {scale_qdot:.6f}, scale_F: {scale_F:.6f}")
                elif num_dofs == 56:
                    scale_q = float(np.min(scale_array[:27]))
                    scale_qdot = float(np.min(scale_array[27:54]))
                    scale_Mankle = float(np.min(scale_array[54:56]))
                    self.result_scale = torch.ones(56, dtype=torch.float32, device=device)
                    self.result_scale[:27] = scale_q
                    self.result_scale[27:54] = scale_qdot
                    self.result_scale[54:56] = scale_Mankle
                    print(f"Computed scale_q: {scale_q:.6f}, scale_qdot: {scale_qdot:.6f}, scale_Mankle: {scale_Mankle:.6f}")
                elif num_dofs == 29:
                    scale_q = float(np.min(scale_array[:27]))
                    scale_Mankle = float(np.min(scale_array[27:29]))
                    self.result_scale = torch.ones(29, dtype=torch.float32, device=device)
                    self.result_scale[:27] = scale_q
                    self.result_scale[27:29] = scale_Mankle
                    print(f"Computed scale_q: {scale_q:.6f}, scale_Mankle: {scale_Mankle:.6f}")
                elif num_dofs == 81:
                    scale_q = float(np.min(scale_array[:27]))
                    scale_qdot = float(np.min(scale_array[27:54]))
                    scale_M = float(np.min(scale_array[-27:]))
                    self.result_scale = torch.ones(81, dtype=torch.float32, device=device)
                    self.result_scale[:27] = scale_q
                    self.result_scale[27:54] = scale_qdot
                    self.result_scale[-27:] = scale_M
                    print(f"Computed scale_q: {scale_q:.6f}, scale_qdot: {scale_qdot:.6f}, scale_M: {scale_M:.6f}")
            else:
                raise ValueError("Scaler dict must contain 'mean_' and 'scale_' keys")
        else:
            raise ValueError("Scaler must be a dictionary with 'mean_' and 'scale_' keys")

    def _preprocess(self, joint_angles_subset):
        if len(joint_angles_subset) != self.num_dofs:
            raise ValueError(f"Expected {self.num_dofs} joint angles, got {len(joint_angles_subset)}")
        if self.scaler is not None:
            joint_angles_tensor = torch.tensor(joint_angles_subset, dtype=torch.float32, device=self.device)
            return ((joint_angles_tensor - self.scaler['mean_']) / self.scaler['scale_']).cpu().numpy()
        else:
            raise ValueError("Scaler is not loaded")

    def _preprocess_torch(self, joint_angles_subset_tensor):
        if self.scaler is not None:
            return (joint_angles_subset_tensor - self.scaler['mean_']) / self.scaler['scale_']
        else:
            raise ValueError("Scaler is not loaded")

    def _postprocess(self, joint_angles_subset):
        if self.scaler is not None:
            joint_angles_tensor = torch.tensor(joint_angles_subset, dtype=torch.float32, device=self.device)
            return (joint_angles_tensor * self.scaler['scale_'] + self.scaler['mean_']).cpu().numpy()
        else:
            raise ValueError("Scaler is not loaded")

    def _postprocess_torch(self, joint_angles_subset_tensor):
        if self.scaler is not None:
            return joint_angles_subset_tensor * self.scaler['scale_'] + self.scaler['mean_']
        else:
            raise ValueError("Scaler is not loaded")

    def _extract_joint_subset(self, full_joints):
        if len(full_joints) == 33:
            return full_joints[6:]
        elif len(full_joints) == 27:
            return full_joints
        else:
            raise ValueError(f"Unexpected joint dimension: {len(full_joints)}")

    def _reconstruct_full_joints(self, subset_joints, original_pelvis):
        full_joints = np.zeros(33)
        full_joints[:6] = original_pelvis
        full_joints[6:] = subset_joints
        return full_joints

    def reconstruct(self, joint_angles, getgrad=False):
        ndim = len(joint_angles.shape)
        joint_angles = torch.from_numpy(joint_angles).to(dtype=torch.float32).to(self.device)
        if getgrad:
            joint_angles.requires_grad_(True)

        subset_joints = joint_angles.unsqueeze(0) if ndim == 1 else joint_angles

        Fxr, Fyr, Fzr, Fxl, Fyl, Fzl = subset_joints[:, 54:102].split(8, dim=1)
        F_vec = torch.concatenate([
            Fyr.sum(dim=1, keepdim=True),
            torch.sqrt(Fxr.sum(dim=1, keepdim=True)**2 + Fzr.sum(dim=1, keepdim=True)**2 + 1e-8),
            Fyl.sum(dim=1, keepdim=True),
            torch.sqrt(Fxl.sum(dim=1, keepdim=True)**2 + Fzl.sum(dim=1, keepdim=True)**2 + 1e-8)
        ], dim=1)
        subset_joints = torch.cat([subset_joints[:, :54], F_vec, subset_joints[:, 102:]], dim=1)

        scaling = torch.ones_like(subset_joints)
        scaling[:, [5, 6, 12, 13]] = 0.0         # mtp and subtalar zeroed
        scaling[:, [3, 10]] = -1                  # knee inverted
        scaling[:, [5+27, 6+27, 12+27, 13+27]] = 0.0
        scaling[:, [3+27, 10+27]] = -1
        scaling[:, [-33+6+3, -33+6+10]] = -1      # knee moment inverted
        scaling[:, [-27+13, -27+6]] = 0.0         # mtp moment zeroed

        subset_joints = subset_joints * scaling
        subset_joints = subset_joints[:, self.mask]
        processed_angles = self._preprocess_torch(subset_joints)

        mu, logvar = self.model.encode(processed_angles)
        recon_subset = self._postprocess_torch(self.model.decode(mu).squeeze(0))
        error = torch.mean(((subset_joints - recon_subset) * self.result_scale)**2)

        if not getgrad:
            return error.detach().cpu().numpy()
        else:
            error.backward(retain_graph=False)
            return joint_angles.grad.detach().cpu().numpy()

    def reconstruct_withgrad(self, joint_angles):
        return self.reconstruct(joint_angles, getgrad=True)


_vae_instance = None

def initialize_vae(model_path, scaler_path, num_dofs=27, latent_dim=20, hidden_dim=512, device='cpu'):
    global _vae_instance
    try:
        _vae_instance = VAEModelWrapper(
            model_path=model_path,
            scaler_path=scaler_path,
            num_dofs=num_dofs,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            device=device
        )
        return True
    except Exception as e:
        print(f"Failed to initialize VAE: {e}")
        return False

def reconstruct(joint_angles_np):
    global _vae_instance
    if _vae_instance is None:
        raise RuntimeError("VAE instances is not initialized, call initialize_vae first!")
    return _vae_instance.reconstruct(joint_angles_np.copy().T)

def reconstruct_withgrad(joint_angles_np):
    global _vae_instance
    if _vae_instance is None:
        raise RuntimeError("VAE instances is not initialized, call initialize_vae first!")
    return _vae_instance.reconstruct_withgrad(joint_angles_np.copy().T)
