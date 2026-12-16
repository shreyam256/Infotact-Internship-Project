
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset

# Device
device = torch.device("cpu")

# Paths
BASE_DIR = Path(__file__).resolve().parents[2]
FRAME_DIR = BASE_DIR / "src" / "dataset" / "processed" / "video_frames"
OUTPUT_DIR = BASE_DIR / "src" / "dataset" / "processed"

# Load preprocessed frames
frame_files = sorted(FRAME_DIR.glob("*.npy"))

if not frame_files:
    raise FileNotFoundError(f"No .npy frames found in {FRAME_DIR}")

frames = np.array([np.load(f) for f in frame_files], dtype=np.float32)

# Normalize frames
frames = frames / 255.0

# Convert to PyTorch tensor
tensor_data = torch.tensor(frames).permute(0, 3, 1, 2)

dataset = TensorDataset(tensor_data)
loader = DataLoader(dataset, batch_size=4, shuffle=True)

# VAE Model
class VAE(nn.Module):
    def __init__(self, latent_dim=128):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU(),
            nn.Flatten()
        )

        self.fc_mu = nn.Linear(64 * 56 * 56, latent_dim)
        self.fc_logvar = nn.Linear(64 * 56 * 56, latent_dim)

        self.decoder_input = nn.Linear(latent_dim, 64 * 56 * 56)

        self.decoder = nn.Sequential(
            nn.Unflatten(1, (64, 56, 56)),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1),
            nn.Sigmoid()
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        encoded = self.encoder(x)
        mu = self.fc_mu(encoded)
        logvar = self.fc_logvar(encoded)
        z = self.reparameterize(mu, logvar)
        decoded = self.decoder(self.decoder_input(z))
        return decoded, mu, logvar

# Initialize model
model = VAE().to(device)
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# Train VAE
model.train()

for epoch in range(5):
    total_loss = 0

    for (batch,) in loader:
        batch = batch.to(device)

        optimizer.zero_grad()

        reconstructed, mu, logvar = model(batch)

        reconstruction_loss = nn.functional.mse_loss(
            reconstructed, batch, reduction="sum"
        )

        kl_loss = -0.5 * torch.sum(
            1 + logvar - mu.pow(2) - logvar.exp()
        )

        loss = reconstruction_loss + kl_loss
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch + 1}/5 - Loss: {total_loss:.2f}")

# Extract latent representations
model.eval()
latent_vectors = []

with torch.no_grad():
    for (batch,) in loader:
        batch = batch.to(device)
        encoded = model.encoder(batch)
        mu = model.fc_mu(encoded)
        latent_vectors.append(mu.cpu().numpy())

latent_vectors = np.concatenate(latent_vectors, axis=0)

# Save latent representations
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

output_path = OUTPUT_DIR / "latent_representations.npy"
np.save(output_path, latent_vectors)

print("\nVAE training completed!")
print("Latent representation shape:", latent_vectors.shape)
print("Saved to:", output_path)