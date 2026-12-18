
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import cv2

from pathlib import Path
from torch.utils.data import Dataset, DataLoader

# Configuration
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "src/dataset/processed/all_frames"
OUTPUT_DIR = BASE_DIR / "src/dataset/processed"
CHECKPOINT_DIR = BASE_DIR / "src/vae/checkpoints"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

LATENT_DIM = 128
IMAGE_SIZE = 64
BATCH_SIZE = 64
EPOCHS = 1
LEARNING_RATE = 0.0001

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Limit CPU thread overhead
torch.set_num_threads(4)

print("Training device:", DEVICE)

# Load image paths in trajectory/frame order
image_paths = []

trajectory_folders = sorted(
    DATA_DIR.glob("trajectory_*"),
    key=lambda p: int(p.name.split("_")[1])
)

for folder in trajectory_folders:
    frames = sorted(
        folder.glob("*.png"),
        key=lambda p: int(p.stem.split("_")[1])
    )
    image_paths.extend(frames)

if len(image_paths) != 7680:
    raise ValueError(f"Expected 7680 images, found {len(image_paths)}")

print("Total training images:", len(image_paths))

# Dataset
class FrameDataset(Dataset):

    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = cv2.imread(str(self.paths[index]))

        if image is None:
            raise ValueError(f"Cannot read {self.paths[index]}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
        image = image.astype(np.float32) / 255.0

        return torch.from_numpy(image).permute(2, 0, 1)

dataset = FrameDataset(image_paths)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

# Smaller VAE architecture for 64x64 images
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

        self.decoder_input = nn.Linear(latent_dim, 64 * 8 * 8)

        self.decoder = nn.Sequential(
            nn.Unflatten(1, (64, 8, 8)),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 3, 4, 2, 1),
            nn.Sigmoid()
        )

    def encode(self, x):
        features = self.encoder(x)
        return self.fc_mu(features), self.fc_logvar(features)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, z):
        return self.decoder(self.decoder_input(z))

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

# Initialize
model = VAE(LATENT_DIM).to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# Training
print("\nStarting optimized VAE training...\n")

for epoch in range(EPOCHS):

    model.train()
    total_loss = 0.0

    for batch_index, batch in enumerate(loader):

        batch = batch.to(DEVICE)

        optimizer.zero_grad()

        reconstructed, mu, logvar = model(batch)

        reconstruction_loss = nn.functional.mse_loss(
            reconstructed, batch
        )

        kl_loss = -0.5 * torch.mean(
            1 + logvar - mu.pow(2) - logvar.exp()
        )

        loss = reconstruction_loss + 0.0001 * kl_loss

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if (batch_index + 1) % 10 == 0:
            print(
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Batch {batch_index + 1}/{len(loader)} | "
                f"Loss: {loss.item():.6f}",
                flush=True
            )

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Average Loss: {total_loss / len(loader):.6f}",
        flush=True
    )

# Save checkpoint
checkpoint_path = CHECKPOINT_DIR / "vae_model_all_frames.pth"

torch.save({
    "model_state_dict": model.state_dict(),
    "latent_dim": LATENT_DIM,
    "image_size": IMAGE_SIZE
}, checkpoint_path)

print("\nVAE checkpoint saved:", checkpoint_path, flush=True)

# Extract latents in original trajectory/frame order
print("\nExtracting latent representations...", flush=True)

model.eval()
all_latents = []

extraction_loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

with torch.no_grad():

    for batch_index, batch in enumerate(extraction_loader):

        batch = batch.to(DEVICE)
        mu, _ = model.encode(batch)

        all_latents.append(mu.cpu().numpy())

        if (batch_index + 1) % 10 == 0:
            print(
                f"Extracted batches: {batch_index + 1}/{len(extraction_loader)}",
                flush=True
            )

all_latents = np.concatenate(all_latents, axis=0)

if len(all_latents) != 7680:
    raise ValueError(f"Expected 7680 latents, got {len(all_latents)}")

all_latents = all_latents.reshape(256, 30, LATENT_DIM)

latent_path = OUTPUT_DIR / "latent_representations_all.npy"
np.save(latent_path, all_latents)

print("\nVAE TRAINING COMPLETED")
print("Latent shape:", all_latents.shape)
print("Finite:", np.isfinite(all_latents).all())
print("Saved latent file:", latent_path)
print("Saved VAE checkpoint:", checkpoint_path)