
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# Locate project files
BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR / "src" / "dit"))

from model import ActionConditionedDiT

# -------------------------------
# Configuration
# -------------------------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

LATENT_DIM = 128
ACTION_DIM = 4
IMAGE_SIZE = 64
SAMPLING_STEPS = 50

DIT_CHECKPOINT = (
    BASE_DIR / "src/dit/checkpoints/dit_model_all_frames.pth"
)

VAE_CHECKPOINT = (
    BASE_DIR / "src/vae/checkpoints/vae_model_all_frames.pth"
)

LATENT_PATH = (
    BASE_DIR / "src/dataset/processed/latent_representations_all.npy"
)

torch.set_num_threads(4)

# -------------------------------
# VAE architecture
# -------------------------------

class VAE(nn.Module):

    def __init__(self, latent_dim=128):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU(),
            nn.Flatten()
        )

        self.fc_mu = nn.Linear(64 * 8 * 8, latent_dim)
        self.fc_logvar = nn.Linear(64 * 8 * 8, latent_dim)

        self.decoder_input = nn.Linear(
            latent_dim, 64 * 8 * 8
        )

        self.decoder = nn.Sequential(
            nn.Unflatten(1, (64, 8, 8)),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 3, 4, 2, 1),
            nn.Sigmoid()
        )

    def decode(self, z):
        return self.decoder(self.decoder_input(z))

# -------------------------------
# WorldForge inference engine
# -------------------------------

class WorldForgeInference:

    def __init__(self):

        print("Loading WorldForge inference engine...")

        # Load trained DiT
        dit_checkpoint = torch.load(
            DIT_CHECKPOINT,
            map_location=DEVICE,
            weights_only=False
        )

        self.dit = ActionConditionedDiT(
            latent_dim=dit_checkpoint["latent_dim"],
            action_dim=dit_checkpoint["action_dim"],
            hidden_dim=dit_checkpoint["hidden_dim"],
            num_heads=dit_checkpoint["num_heads"],
            num_layers=dit_checkpoint["num_layers"]
        ).to(DEVICE)

        self.dit.load_state_dict(
            dit_checkpoint["model_state_dict"]
        )

        self.dit.eval()

        # Load diffusion schedule
        self.betas = dit_checkpoint["betas"].to(DEVICE)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(
            self.alphas, dim=0
        )

        self.action_mean = torch.as_tensor(
            dit_checkpoint["action_mean"],
            dtype=torch.float32,
            device=DEVICE
        )

        self.action_std = torch.as_tensor(
            dit_checkpoint["action_std"],
            dtype=torch.float32,
            device=DEVICE
        )

        self.action_std = torch.where(
            self.action_std < 1e-8,
            torch.ones_like(self.action_std),
            self.action_std
        )

        # Load trained VAE
        vae_checkpoint = torch.load(
            VAE_CHECKPOINT,
            map_location=DEVICE,
            weights_only=False
        )

        self.vae = VAE(LATENT_DIM).to(DEVICE)

        self.vae.load_state_dict(
            vae_checkpoint["model_state_dict"]
        )

        self.vae.eval()

        # Load real latent context
        all_latents = np.load(LATENT_PATH)

        if all_latents.shape != (256, 30, 128):
            raise ValueError(
                f"Unexpected latent shape: {all_latents.shape}"
            )

        # Start from the first four frames of trajectory 0
        initial_context = all_latents[0, :4]

        self.context = torch.tensor(
            initial_context,
            dtype=torch.float32,
            device=DEVICE
        ).unsqueeze(0)

        self.action_vectors = {
            "MOVE_FORWARD": [1, 0, 0, 0],
            "TURN_LEFT": [0, 1, 0, 0],
            "TURN_RIGHT": [0, 0, 1, 0],
            "MOVE_BACKWARD": [0, 0, 0, 1],
            "IDLE": [0, 0, 0, 0]
        }

        self.generator = torch.Generator(
            device=DEVICE
        ).manual_seed(42)

        print("DiT checkpoint loaded.")
        print("VAE checkpoint loaded.")
        print("Initial context:", tuple(self.context.shape))
        print("Device:", DEVICE)

    @torch.no_grad()
    def predict_latent(self, action_name):

        if action_name not in self.action_vectors:
            raise ValueError(
                f"Invalid action: {action_name}"
            )

        action = torch.tensor(
            self.action_vectors[action_name],
            dtype=torch.float32,
            device=DEVICE
        ).unsqueeze(0)

        action = (
            action - self.action_mean
        ) / self.action_std

        # Start from Gaussian noise
        noisy_latent = torch.randn(
            (1, LATENT_DIM),
            device=DEVICE,
            generator=self.generator
        )

        # Deterministic DDIM sampling
        sampling_times = torch.linspace(
            999,
            0,
            SAMPLING_STEPS,
            device=DEVICE
        ).long()

        for index, timestep in enumerate(sampling_times):

            t = timestep.reshape(1)

            predicted_noise = self.dit(
                noisy_latent,
                self.context,
                action,
                t
            )

            alpha_bar = self.alpha_bars[timestep]

            predicted_original = (
                noisy_latent
                - torch.sqrt(1.0 - alpha_bar) * predicted_noise
            ) / torch.sqrt(alpha_bar)

            if index + 1 < len(sampling_times):

                previous_t = sampling_times[index + 1]
                previous_alpha_bar = self.alpha_bars[previous_t]

            else:
                previous_alpha_bar = torch.tensor(
                    1.0, device=DEVICE
                )

            noisy_latent = (
                torch.sqrt(previous_alpha_bar)
                * predicted_original
                +
                torch.sqrt(1.0 - previous_alpha_bar)
                * predicted_noise
            )

        # Update autoregressive context
        next_latent = noisy_latent

        self.context = torch.cat(
            [self.context[:, 1:, :], next_latent.unsqueeze(1)],
            dim=1
        )

        return next_latent

    @torch.no_grad()
    def generate_frame(self, action_name):

        latent = self.predict_latent(action_name)

        # Decode latent into RGB image
        reconstructed = self.vae.decode(latent)

        image = reconstructed[0].cpu().numpy()

        image = np.transpose(image, (1, 2, 0))

        image = np.clip(
            image * 255.0, 0, 255
        ).astype(np.uint8)

        return image

if __name__ == "__main__":

    engine = WorldForgeInference()

    frame = engine.generate_frame("MOVE_FORWARD")

    output_dir = BASE_DIR / "outputs/day6"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "inference_test.png"

    import cv2

    cv2.imwrite(
        str(output_path),
        cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    )

    print("Generated frame shape:", frame.shape)
    print("Saved test frame:", output_path)