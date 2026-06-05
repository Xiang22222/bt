import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils
from torch.utils.data import DataLoader, TensorDataset, random_split
import numpy as np
import matplotlib.pyplot as plt
import os
from tqdm import tqdm
import pickle
import random
import yaml
import argparse

from src.data.addBiomechanicsDataset import AddBiomechanicsDataset, target_dof_names

addbiomechanics_path = "/home/public/data/AddBiomechanicsDataset/train/With_Arm/"

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

def load_data(data_root_path, geometry_path, batch_size=64, train_split=0.8):
    dataset = AddBiomechanicsDataset(
        addbiomechanics_path,
        geometry_folder='',
        window_size=1,
        device='gpu' if torch.cuda.is_available() else 'cpu',
        testing_with_short_dataset=False
    )

    train_size = int(train_split * len(dataset))
    val_size = int(len(dataset) - train_size)
    generator = torch.Generator().manual_seed(42)
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=generator)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=8)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=True, num_workers=12)

    mean, std, n_batches = [{key: 0 for key in state_keys} for _ in range(2)] + [0]
    print('Getting scaler')
    for (data, _, _, _) in tqdm(train_loader):
        for key in state_keys:
            batch_data = data[key].numpy()
            mean[key] += np.mean(batch_data, axis=0)
            std[key] += np.var(batch_data, axis=0)
        n_batches += 1

    mean = np.array(np.hstack([mean[key] for key in state_keys])).flatten()
    std = np.array(np.hstack([std[key] for key in state_keys])).flatten()
    mean /= n_batches
    std = np.sqrt(std / n_batches)
    std[std == 0] = 1
    for i, key in enumerate(target_dof_names):
        print(f"{key}: mean={mean[i]:.4f}, std={std[i]:.4f}")
        if 'vel' in state_keys:
            print(f"{key}_vel: mean={mean[i+27]:.4f}, std={std[i+27]:.4f}")
    if "force" in state_keys:
        for i, key in enumerate(['Fy_r', 'Flat_r', 'Fy_l', 'Flat_l']):
            print(f"{key}: mean={mean[-4+i]:.4f}, std={std[-4+i]:.4f}")

    return train_loader, val_loader, {'mean_': torch.tensor(mean, dtype=torch.float32, device='cuda' if torch.cuda.is_available() else 'cpu'),
                                       'scale_': torch.tensor(std, dtype=torch.float32, device='cuda' if torch.cuda.is_available() else 'cpu')}


class BiomechPriorVAE(nn.Module):
    def __init__(self, num_dofs, latent_dim=20, hidden_dim=512):
        super(BiomechPriorVAE, self).__init__()

        self.num_dofs = num_dofs
        self.latent_dim = latent_dim

        self.encoder = nn.Sequential(
            nn.LayerNorm(num_dofs),
            nn.Linear(num_dofs, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.RMSNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        self.decoder_base = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.RMSNorm(hidden_dim),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.decoder_mu = nn.Linear(hidden_dim, num_dofs)
        self.decoder_logvar = nn.Linear(hidden_dim, num_dofs)

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, x):
        h = self.decoder_base(x)
        return self.decoder_mu(h), self.decoder_logvar(h)

    def forward(self, x):
        enc_mu, enc_logvar = self.encode(x)
        z = self.reparameterize(enc_mu, enc_logvar)
        dec_mu, dec_logvar = self.decode(z)
        return dec_mu, dec_logvar, enc_mu, enc_logvar


def vae_loss(x, dec_mu, dec_logvar, enc_mu, enc_logvar, beta,
             logvar_min=-7.0, logvar_max=7.0):
    # Clamp prevents variance collapse: var->inf to hide large residuals early, var->0 once mu fits.
    dec_logvar = dec_logvar.clamp(logvar_min, logvar_max)
    dec_var = torch.exp(dec_logvar)
    recon_loss = F.gaussian_nll_loss(dec_mu, x, dec_var, reduction='sum') / x.size(0)
    kl_loss = -0.5 * torch.sum(1 + enc_logvar - enc_mu.pow(2) - enc_logvar.exp(), dim=1).mean()
    total_loss = recon_loss + beta * kl_loss
    return total_loss, recon_loss, kl_loss


class BiomechPriorVAETrainer:
    def __init__(self,
                 model: BiomechPriorVAE,
                 device = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.training_history = {'loss': [], 'recon_loss': [], 'kl_loss': []}

    def train_epoch(self, train_loader, optimizer, beta=1.0, scaler=None):
        self.model.train()
        epoch_loss = 0
        epoch_recon_loss = 0
        epoch_kl_loss = 0

        for batch_idx, (data, _, _, _) in enumerate(tqdm(train_loader, desc="Training")):
            data = torch.concat([data[key] for key in state_keys], dim=-1)
            data = data.to(self.device)
            if scaler is not None:
                data = (data - scaler['mean_']) / scaler['scale_']
            optimizer.zero_grad()

            dec_mu, dec_logvar, enc_mu, enc_logvar = self.model(data)
            loss, recon_loss, kl_loss = vae_loss(x=data, dec_mu=dec_mu, dec_logvar=dec_logvar, enc_mu=enc_mu, enc_logvar=enc_logvar, beta=beta)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()
            epoch_recon_loss += recon_loss.item()
            epoch_kl_loss += kl_loss.item()

            if batch_idx == 1000:
                continue

        num_batches = batch_idx + 1
        return {
            'loss': epoch_loss / num_batches,
            'recon_loss': epoch_recon_loss / num_batches,
            'kl_loss': epoch_kl_loss / num_batches
        }

    def train(self, train_loader, val_loader, num_epochs=100, learning_rate=1e-3, beta=1.0, save_path=None, scaler=None):
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.8, patience=10)

        start_epoch = 0
        best_val_loss = float('inf')
        last_ckpt_path = save_path.replace('_best_', '_last_') if save_path else None

        if last_ckpt_path and os.path.exists(last_ckpt_path):
            print(f"Resuming training from last checkpoint: {last_ckpt_path}")
            ckpt = torch.load(last_ckpt_path, map_location=self.device)
            self.model.load_state_dict(ckpt['model_state_dict'])
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            start_epoch = ckpt['epoch'] + 1
            best_val_loss = ckpt.get('best_val_loss', float('inf'))
            print(f"Resuming from epoch {start_epoch}. Best validation loss so far: {best_val_loss:.4f}")

        for epoch in range(start_epoch, num_epochs):
            train_metrics = self.train_epoch(train_loader=train_loader, optimizer=optimizer, beta=beta, scaler=scaler)

            if val_loader is not None:
                val_metrics = self.validate(val_loader=val_loader, beta=beta, scaler=scaler)
                scheduler.step(val_metrics['loss'])

                print(f"Epoch {epoch+1}/{num_epochs}:")
                print(f"Train Loss: {train_metrics['loss']:.4f}, Recon: {train_metrics['recon_loss']:.4f}, KL: {train_metrics['kl_loss']:.4f}")
                print(f"Val Loss: {val_metrics['loss']:.4f}, Recon: {val_metrics['recon_loss']:.4f}, KL: {val_metrics['kl_loss']:.4f}")

                if val_metrics['loss'] < best_val_loss:
                    best_val_loss = val_metrics['loss']
                    if save_path:
                        torch.save(self.model.state_dict(), save_path)
                        print("Best model saved!")
            else:
                print(f"Epoch {epoch+1}/{num_epochs}:")
                print(f"Train Loss: {train_metrics['loss']:.4f}, Recon: {train_metrics['recon_loss']:.4f}, KL: {train_metrics['kl_loss']:.4f}")

            if last_ckpt_path:
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_val_loss': best_val_loss,
                }
                torch.save(checkpoint, last_ckpt_path)
                print(f"Last epoch checkpoint saved to {last_ckpt_path}")

            self.training_history['loss'].append(train_metrics['loss'])
            self.training_history['recon_loss'].append(train_metrics['recon_loss'])
            self.training_history['kl_loss'].append(train_metrics['kl_loss'])

    def validate(self, val_loader, beta=1.0, scaler=None):
        self.model.eval()
        val_loss = 0
        val_recon_loss = 0
        val_kl_loss = 0

        with torch.no_grad():
            for i, (data, _, _, _) in enumerate(val_loader):
                data = torch.concat([data[key] for key in state_keys], dim=-1)
                data = data.to(self.device)
                if scaler is not None:
                    data = (data - scaler['mean_']) / scaler['scale_']

                dec_mu, dec_logvar, enc_mu, enc_logvar = self.model(data)
                loss, recon_loss, kl_loss = vae_loss(x=data, dec_mu=dec_mu, dec_logvar=dec_logvar, enc_mu=enc_mu, enc_logvar=enc_logvar, beta=beta)

                val_loss += loss.item()
                val_recon_loss += recon_loss.item()
                val_kl_loss += kl_loss.item()

                if i == 500:
                    continue

            num_batches = i + 1
            return {
                'loss': val_loss / num_batches,
                'recon_loss': val_recon_loss / num_batches,
                'kl_loss': val_kl_loss / num_batches
            }

    def test(self, val_loader, scaler):
        self.model.eval()
        result = []

        with torch.no_grad():
            for i, (data, _, _, _) in enumerate(val_loader):
                data = torch.concat([data[key] for key in state_keys], dim=-1)
                data = data.to(self.device)
                if scaler is not None:
                    data = (data - scaler['mean_']) / scaler['scale_']
                dec_mu, dec_logvar, enc_mu, enc_logvar = self.model(data)
                result.append({
                    'original': data.cpu().numpy(),
                    'recon': dec_mu.cpu().numpy()
                })

        return result

    def visualize_history(self):
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].plot(self.training_history['loss'])
        axes[0].set_title('Total Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[1].plot(self.training_history['recon_loss'])
        axes[1].set_title('Reconstruction Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[2].plot(self.training_history['kl_loss'])
        axes[2].set_title('KL Divergence Loss')
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('Loss')
        plt.tight_layout()


def train_model(
        data_root_path,
        geometry_path,
        output_path,
        latent_dim=20,
        batch_size=64,
        num_dofs=27,
        model_type="q",
        num_epochs=100,
        learning_rate=1e-3,
        beta=1.0,
        train_split=0.8,
        scaler=None,
        config=None
):
    model_output_path = os.path.join(output_path, model_type)
    os.makedirs(model_output_path, exist_ok=True)
    save_path = os.path.join(model_output_path, f"BiomechPriorVAE_best_{num_dofs}.pth")
    scaler_path = os.path.join(model_output_path, f"scaler_{num_dofs}.pkl")
    config_path = os.path.join(model_output_path, "config.yaml")

    if config is not None:
        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        print(f"Config saved to: {config_path}")

    train_loader, val_loader, scaler = load_data(
        data_root_path=data_root_path,
        geometry_path=geometry_path,
        batch_size=batch_size,
        train_split=train_split
    )
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"Scaler saved to: {scaler_path}")

    model = BiomechPriorVAE(num_dofs=num_dofs, latent_dim=latent_dim)
    trainer = BiomechPriorVAETrainer(model=model)

    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=num_epochs,
        learning_rate=learning_rate,
        beta=beta,
        save_path=save_path,
        scaler=scaler
    )
    trainer.visualize_history()

    print("Training complete!")
    return model, trainer

def test_model(
        data_root_path,
        geometry_path,
        model_path,
        scaler_path,
        latent_dim=20,
        batch_size=64,
        num_dofs=27,
        train_split=0.8,
):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Scaler file not found: {scaler_path}")

    train_loader, val_loader, scaler = load_data(
        data_root_path=data_root_path,
        geometry_path=geometry_path,
        batch_size=batch_size,
        train_split=train_split
    )
    print("Data loaded successfully!")

    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    print("Scaler loaded successfully!")

    model = BiomechPriorVAE(num_dofs=num_dofs, latent_dim=latent_dim)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    print(f"Model loaded successfully on {device}!")

    trainer = BiomechPriorVAETrainer(model=model, device=device)
    return model, trainer, scaler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train/test BiomechPriorVAE (NLL variant)")
    parser.add_argument('--config', type=str, default=None, help='Path to YAML config')
    parser.add_argument('--mode', type=str, default=None, help='Mode override: train/test')
    parser.add_argument('--model_type', type=str, default=None, help='Model type override')
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = args.config if args.config is not None else os.path.join(script_dir, "../configs/vaetrainer.yaml")

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    if args.mode is not None:
        config['mode'] = args.mode
    if args.model_type is not None:
        config['model_type'] = args.model_type

    set_seed(config['training']['seed'])

    mode = config['mode']
    model_type = config['model_type']

    data_root_path = os.path.join(script_dir, config['data']['data_root_path'])
    geometry_path = os.path.join(script_dir, config['data']['geometry_path'])
    output_path = os.path.join(script_dir, "../result/model_nll/")
    analysis_path = os.path.join(script_dir, config['paths']['analysis_path'])

    num_dofs = config['model']['num_dofs'][model_type]
    latent_dim = config['model']['latent_dim']
    state_keys = config['model']['state_keys'][model_type]

    batch_size = config['data']['batch_size']
    train_split = config['data']['train_split']
    num_epochs = config['training']['num_epochs']
    learning_rate = config['training']['learning_rate']
    beta = config['training']['beta']

    print(f"Config loaded from: {config_path}")
    print(f"Mode: {mode}, Model Type: {model_type}, Num DOFs: {num_dofs}")

    if mode == "train":
        print("Starting training...")
        model, trainer = train_model(
            data_root_path=data_root_path,
            geometry_path=geometry_path,
            output_path=output_path,
            latent_dim=latent_dim,
            batch_size=batch_size,
            num_dofs=num_dofs,
            model_type=model_type,
            num_epochs=num_epochs,
            learning_rate=learning_rate,
            beta=beta,
            train_split=train_split,
            config=config,
        )
    elif mode == "test":
        print("Starting testing...")
        model_path = os.path.join(output_path, model_type, f"BiomechPriorVAE_best_{num_dofs}.pth")
        scaler_path = os.path.join(output_path, model_type, f"scaler_{num_dofs}.pkl")
        model, trainer, scaler = test_model(
            data_root_path=data_root_path,
            geometry_path=geometry_path,
            model_path=model_path,
            scaler_path=scaler_path,
            latent_dim=latent_dim,
            batch_size=batch_size,
            num_dofs=num_dofs,
            train_split=train_split,
        )
    else:
        print("Invalid mode! Please select 'train' or 'test' mode.")

    plt.show()
