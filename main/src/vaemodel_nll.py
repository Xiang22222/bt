import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pickle
import io
from sklearn.preprocessing import StandardScaler
import os
from src.vaetrainer_nll import BiomechPriorVAE


# Custom unpickler that maps CUDA tensors to CPU
class CPUUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'torch.storage' and name == '_load_from_bytes':
            return lambda b: torch.load(io.BytesIO(b), map_location='cpu', weights_only=False)
        else:
            return super().find_class(module, name)


#add error_case to select different loss functions and set all scale to 1

class VAEModelWrapper:
    def __init__(self, model_path, scaler_path, num_dofs=27, latent_dim=20, hidden_dim=512, device='cpu'):
        self.device = device
        self.num_dofs = num_dofs
        # Extract model_type from model_path: path/<model_type>/filename
        self.model_type = os.path.basename(os.path.dirname(model_path))
        self.mask = torch.zeros(91, dtype=torch.bool, device=device)
        if num_dofs == 27:
            self.mask[:27] = True
            self.result_scale = torch.ones(27, dtype=torch.float32, device=device)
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
            self.result_scale = torch.ones(54, dtype=torch.float32, device=device)
        elif num_dofs == 31:
            self.mask[:27] = True
            self.mask[54:58] = True
            self.result_scale = torch.ones(31, dtype=torch.float32, device=device)
            #self.result_scale[-4:] = 27/4 # Scale force dimensions so that they weigh equally
        elif num_dofs == 58:
            self.mask[:54] = True
            self.mask[54:58] = True
            self.result_scale = torch.ones(58, dtype=torch.float32, device=device)
            #self.result_scale[-4:] = 27/4 # Scale force dimensions so that they weigh equally
        elif num_dofs == 56: # Q, Qdot and M_ankle
            self.mask[:27] = True
            self.mask[27:54] = True
            self.mask[58+10] = True # right ankle
            self.mask[58+17] = True # left ankle
            self.result_scale = torch.ones(56, dtype=torch.float32, device=device)
            #self.result_scale[-2:] = 27/2 # Scale force dimensions so that they weigh equally
        elif num_dofs == 29: # Q and M_ankle
            self.mask[:27] = True
            self.mask[58+10] = True # right ankle
            self.mask[58+17] = True # left ankle
            self.result_scale = torch.ones(29, dtype=torch.float32, device=device)  
            #self.result_scale[-2:] = 27/2 # Scale force dimensions so that they weigh equally
        elif num_dofs == 81: # Q, Qdot and M
            self.mask[:27] = True
            self.mask[27:54] = True
            self.mask[-27:] = True
            self.result_scale = torch.ones(81, dtype=torch.float32, device=device)
            #self.result_scale[-27:] = 1 # scaling for torque dimensions
            #self.result_scale[27:54] = 1 # scaling for velocity dimensions
        else:
            raise ValueError(f"Unsupported num_dofs: {num_dofs}, only 27 or 54 are supported.")

        # 91-D state layout: q=[0,27), qdot=[27,54), F=[54,58), tau=[58,91)
        self.feature_groups = self._build_feature_groups()

        self.model = BiomechPriorVAE(
            num_dofs=num_dofs,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim
        ).to(device)
        # Force CPU loading to avoid CUDA deserialization issues, then move to device
        state_dict = torch.load(model_path, map_location='cpu')
        self.model.load_state_dict(state_dict)
        self.model.eval()
        print(f"Successfully loaded VAE model from: {model_path}")

        # Load scaler dictionary with mean_ and scale_ tensors
        # Use custom unpickler to handle CUDA->CPU tensor remapping
        self.scaler = None
        try:
            # Try torch.load first (works for files saved with torch.save)
            self.scaler = torch.load(scaler_path, map_location='cpu', weights_only=False)
        except Exception as e1:
            print(f"torch.load failed for scaler: {e1}, trying CPU unpickler...")
            try:
                # Use custom unpickler for files saved with pickle containing CUDA tensors
                with open(scaler_path, 'rb') as f:
                    self.scaler = CPUUnpickler(f).load()
            except Exception as e2:
                print(f"CPUUnpickler failed: {e2}, trying regular pickle...")
                # Last resort - regular pickle (will fail if CUDA tensors present)
                with open(scaler_path, 'rb') as f:
                    self.scaler = pickle.load(f)
        print(f"Successfully loaded scaler from: {scaler_path}")

        # Check if scaler is a dict with mean_ and scale_
        if isinstance(self.scaler, dict):
            if 'mean_' in self.scaler and 'scale_' in self.scaler:
                # Convert to device if needed
                if isinstance(self.scaler['mean_'], torch.Tensor):
                    self.scaler['mean_'] = self.scaler['mean_'].to(device)
                    self.scaler['scale_'] = self.scaler['scale_'].to(device)
                else:
                    # Convert numpy arrays to tensors
                    self.scaler['mean_'] = torch.tensor(self.scaler['mean_'], dtype=torch.float32, device=device)
                    self.scaler['scale_'] = torch.tensor(self.scaler['scale_'], dtype=torch.float32, device=device)
                print(f"Scaler expects {len(self.scaler['mean_'])} features")
                if len(self.scaler['mean_']) != num_dofs:
                    raise ValueError(f"Scaler expects {len(self.scaler['mean_'])} features, but VAE is configured for {num_dofs}")
            else:
                raise ValueError("Scaler dict must contain 'mean_' and 'scale_' keys")
        else:
            raise ValueError("Scaler must be a dictionary with 'mean_' and 'scale_' keys")

        # Baseline calibration: computed for diagnostics, not subtracted from the OCP cost.
        with torch.no_grad():
            N = 256
            # Sample N(0, I) in normalized space (which is what the encoder sees)
            x_norm = torch.randn(N, num_dofs, dtype=torch.float32, device=device)
            enc_mu, _ = self.model.encode(x_norm)
            dec_mu, dec_logvar = self.model.decode(enc_mu)
            dec_logvar = dec_logvar.clamp(-7.0, 7.0)
            dec_var = torch.exp(dec_logvar)
            nll_per_elem = 0.5 * dec_logvar + 0.5 * (x_norm - dec_mu) ** 2 / dec_var \
                           + 0.5 * float(np.log(2 * np.pi))
            self.nll_baseline = float(nll_per_elem.mean())
        print(f"NLL baseline calibration ({self.model_type}): {self.nll_baseline:.4f}")

    def _build_feature_groups(self):
        raw_blocks = [
            ('q',    0,  27),
            ('qdot', 27, 54),
            ('F',    54, 58),
            ('tau',  58, 91),
        ]
        groups = []
        masked_pos = 0
        for name, lo, hi in raw_blocks:
            n = int(self.mask[lo:hi].sum().item())
            if n > 0:
                groups.append((name, masked_pos, masked_pos + n))
                masked_pos += n
        # Sanity: total masked features must equal num_dofs
        assert masked_pos == self.num_dofs, (
            f"feature_groups cover {masked_pos} dims but num_dofs={self.num_dofs}")
        return groups

    #Process data using scaler
    def _preprocess(self, joint_angles_subset):
        if len(joint_angles_subset) != self.num_dofs:
            raise ValueError(f"Expected {self.num_dofs} joint angles, got {len(joint_angles_subset)}")
        if self.scaler is not None:
            joint_angles_tensor = torch.tensor(joint_angles_subset, dtype=torch.float32, device=self.device)
            joint_angles_scaled = (joint_angles_tensor - self.scaler['mean_']) / self.scaler['scale_']
            return joint_angles_scaled.cpu().numpy()
        else:
            raise ValueError("Scaler is not loaded")
        
    def _preprocess_torch(self, joint_angles_subset_tensor):
        if self.scaler is not None:
            joint_angles_scaled = (joint_angles_subset_tensor - self.scaler['mean_']) / self.scaler['scale_']
            return joint_angles_scaled
        else:
            raise ValueError("Scaler is not loaded")

    def _postprocess(self, joint_angles_subset):
        if self.scaler is not None:
            joint_angles_tensor = torch.tensor(joint_angles_subset, dtype=torch.float32, device=self.device)
            joint_angles_unscaled = joint_angles_tensor * self.scaler['scale_'] + self.scaler['mean_']
            return joint_angles_unscaled.cpu().numpy()
        else:
            raise ValueError("Scaler is not loaded")

    def _postprocess_torch(self, joint_angles_subset_tensor):
        if self.scaler is not None:
            joint_angles_unscaled = joint_angles_subset_tensor * self.scaler['scale_'] + self.scaler['mean_']
            return joint_angles_unscaled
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

    #Reconstruct the joint angle (without gradient), return the reconstruction error
    def reconstruct(self, joint_angles, getgrad=False):
        ndim = len(joint_angles.shape) 
        # Convert to tensor if numpy array
        if getgrad:
            joint_angles = torch.from_numpy(joint_angles).to(dtype=torch.float32).to(self.device)
            joint_angles.requires_grad_(True)
        else:
            joint_angles = torch.from_numpy(joint_angles).to(dtype=torch.float32).to(self.device)

        if ndim == 1:
            subset_joints = joint_angles.unsqueeze(0)  # Add batch dimension
        else:
            subset_joints = joint_angles
        
        # Accumulate the forces - 8 dim for each Fx, Fy, Fz for each foot
        Fxr, Fyr, Fzr, Fxl, Fyl, Fzl = subset_joints[:, 54:102].split(8, dim=1)
        F_vec = torch.concatenate([
            Fyr.sum(dim=1,keepdim=True),
            torch.sqrt(Fxr.sum(dim=1,keepdim=True)**2 + Fzr.sum(dim=1,keepdim=True)**2 + 1e-8),
            Fyl.sum(dim=1,keepdim=True),
            torch.sqrt(Fxl.sum(dim=1,keepdim=True)**2 + Fzl.sum(dim=1,keepdim=True)**2 + 1e-8)
        ],dim=1)
        subset_joints = torch.cat([subset_joints[:, :54], F_vec, subset_joints[:, 102:]], dim=1)
        # Set mtp and subtalar to zero for foot joints
        scaling = torch.ones_like(subset_joints)
        scaling[:,[5,6,12,13]] = 0.0
        scaling[:,[3,10]] = -1 # Knee inverted
        scaling[:,[5+27,6+27,12+27,13+27]] = 0.0
        scaling[:,[3+27,10+27]] = -1
        scaling[:, [-33+6+3, -33+6+10]] = -1 # knee moment inverted
        scaling[:, [-27+13, -27+6]] = 0.0 # mtp moment zeroed

        subset_joints = subset_joints * scaling
        subset_joints = subset_joints[:,self.mask]
        processed_angles = self._preprocess_torch(subset_joints)

        x = processed_angles
        enc_mu, enc_logvar = self.model.encode(x)
        #z = self.model.reparameterize(enc_mu, enc_logvar)
        dec_mu, dec_logvar = self.model.decode(enc_mu)
        # Three stabilisations as described in the thesis (Section 3.2):
        # (1) Inference-time clamp [-7, 7] — same interval used during training.
        # (2) Detach dec_logvar from autograd — removes ∂σ²/∂x gradient terms
        #     that can cause Restoration Failed in IPOPT.
        # (3) q-anchor — divide each group's precision by its median so the
        #     median q-precision equals 1 across all NLL variants.
        dec_logvar = dec_logvar.clamp(-7.0, 7.0).detach()
        dec_var = torch.exp(dec_logvar).squeeze(0)
        precision = 1.0 / dec_var

        precision_anchored = torch.empty_like(precision)
        for _name, lo, hi in self.feature_groups:
            anchor = precision[lo:hi].median().detach()
            precision_anchored[lo:hi] = precision[lo:hi] / anchor

        R = 0.5 * (processed_angles - dec_mu.squeeze(0)) ** 2 * precision_anchored
        error = R.mean()




        if not getgrad:
            return error.detach().cpu().numpy()
        else: 
            error.backward(retain_graph=False)
            return joint_angles.grad.detach().cpu().numpy()

    #Reconstruct the joint angle (with gradient w.r.t original scale), return the gradient
    def reconstruct_withgrad(self, joint_angles):
        return self.reconstruct(joint_angles, getgrad=True)


#Initialize a instance to get the result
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
    
    joint_angles = joint_angles_np.copy().T
    error = _vae_instance.reconstruct(joint_angles)

    return error

def reconstruct_withgrad(joint_angles_np):
    global _vae_instance
    if _vae_instance is None:
        raise RuntimeError("VAE instances is not initialized, call initialize_vae first!")
    
    joint_angles = joint_angles_np.copy().T
    gradient = _vae_instance.reconstruct_withgrad(joint_angles)

    return gradient