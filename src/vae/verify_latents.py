
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

file_path = BASE_DIR / "src" / "dataset" / "processed" / "latent_representations.npy"

latents = np.load(file_path)

print("Latent Verification Successful!")
print("Shape:", latents.shape)
print("Data Type:", latents.dtype)
print("Minimum:", latents.min())
print("Maximum:", latents.max())
print("Mean:", latents.mean())
print("Standard Deviation:", latents.std())

assert latents.shape == (30, 128), "Unexpected latent shape!"
assert np.isfinite(latents).all(), "Invalid values detected!"

print("All checks passed!")