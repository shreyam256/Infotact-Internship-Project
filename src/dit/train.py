
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

from model import ActionConditionedDiT

# -----------------------------
# 1. Configuration
# -----------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "src/dataset/processed/action_conditioned_dataset.npz"

CHECKPOINT_DIR = BASE_DIR / "src/dit/checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

EPOCHS = 300
BATCH_SIZE = 8
LEARNING_RATE = 0.0001
TIMESTEPS = 1000

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training device:", DEVICE)

# -----------------------------
# 2. Load dataset
# -----------------------------

data = np.load(DATA_PATH)

contexts = data["contexts"].astype(np.float32)
actions = data["actions"].astype(np.float32)
targets = data["targets"].astype(np.float32)

print("Context shape:", contexts.shape)
print("Action shape:", actions.shape)
print("Target shape:", targets.shape)

if contexts.ndim != 3:
    raise ValueError("Contexts must have shape (samples, frames, latent_dim).")

if not (len(contexts) == len(actions) == len(targets)):
    raise ValueError("Dataset lengths do not match.")

if not all(
    np.isfinite(x).all()
    for x in [contexts, actions, targets]
):
    raise ValueError("Dataset contains NaN or infinite values.")

sequence_length = contexts.shape[1]
latent_dim = contexts.shape[2]
action_dim = actions.shape[1]

if sequence_length != 4:
    raise ValueError("This model currently expects 4 previous frames.")

# -----------------------------
# 3. PyTorch Dataset
# -----------------------------

class ActionDataset(Dataset):

    def __init__(self, contexts, actions, targets):
        self.contexts = torch.tensor(contexts)
        self.actions = torch.tensor(actions)
        self.targets = torch.tensor(targets)

    def __len__(self):
        return len(self.contexts)

    def __getitem__(self, index):
        return (
            self.contexts[index],
            self.actions[index],
            self.targets[index]
        )

dataset = ActionDataset(contexts, actions, targets)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

# -----------------------------
# 4. Initialize DiT
# -----------------------------

model = ActionConditionedDiT(
    latent_dim=latent_dim,
    action_dim=action_dim,
    hidden_dim=128,
    num_heads=4,
    num_layers=4
).to(DEVICE)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

loss_function = nn.MSELoss()

# -----------------------------
# 5. Diffusion noise scheduler
# -----------------------------

betas = torch.linspace(
    0.0001,
    0.02,
    TIMESTEPS,
    device=DEVICE
)

alphas = 1.0 - betas
alpha_bars = torch.cumprod(alphas, dim=0)

def add_noise(original, noise, timesteps):

    alpha_bar = alpha_bars[timesteps].unsqueeze(1)

    noisy = (
        torch.sqrt(alpha_bar) * original
        + torch.sqrt(1.0 - alpha_bar) * noise
    )

    return noisy

# -----------------------------
# 6. Training
# -----------------------------

print("\nStarting multi-frame DiT training...\n")

for epoch in range(EPOCHS):

    model.train()
    total_loss = 0.0

    for context, action, target in loader:

        context = context.to(DEVICE)
        action = action.to(DEVICE)
        target = target.to(DEVICE)

        noise = torch.randn_like(target)

        timesteps = torch.randint(
            0,
            TIMESTEPS,
            (target.shape[0],),
            device=DEVICE
        )

        noisy_target = add_noise(
            target,
            noise,
            timesteps
        )

        predicted_noise = model(
            noisy_target,
            context,
            action,
            timesteps
        )

        loss = loss_function(
            predicted_noise,
            noise
        )

        optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(loader)

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Loss: {average_loss:.6f}"
        )

# -----------------------------
# 7. Save checkpoint
# -----------------------------

checkpoint_path = CHECKPOINT_DIR / "dit_model.pth"

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "latent_dim": latent_dim,
        "action_dim": action_dim,
        "sequence_length": sequence_length,
        "hidden_dim": 128,
        "num_heads": 4,
        "num_layers": 4,
        "timesteps": TIMESTEPS,
        "betas": betas.detach().cpu()
    },
    checkpoint_path
)

print("\nMulti-frame DiT training completed!")
print("Final loss:", average_loss)
print("Checkpoint saved:", checkpoint_path)