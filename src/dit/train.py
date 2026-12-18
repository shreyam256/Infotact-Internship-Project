
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from pathlib import Path

from model import ActionConditionedDiT

# --------------------------------
# 1. Configuration
# --------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "src/dataset/processed/action_conditioned_dataset_all.npz"

CHECKPOINT_DIR = BASE_DIR / "src/dit/checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = CHECKPOINT_DIR / "dit_model_all_frames.pth"

EPOCHS = 20
BATCH_SIZE = 64
LEARNING_RATE = 0.0001
TIMESTEPS = 1000

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.set_num_threads(4)

print("Training device:", DEVICE)

# --------------------------------
# 2. Load dataset
# --------------------------------

print("\nLoading complete dataset...")

data = np.load(DATA_PATH)

contexts = data["contexts"].astype(np.float32)
actions = data["actions"].astype(np.float32)
targets = data["targets"].astype(np.float32)

print("Contexts:", contexts.shape)
print("Actions:", actions.shape)
print("Targets:", targets.shape)

if contexts.shape != (6656, 4, 128):
    raise ValueError(f"Unexpected context shape: {contexts.shape}")

if actions.shape != (6656, 4):
    raise ValueError(f"Unexpected action shape: {actions.shape}")

if targets.shape != (6656, 128):
    raise ValueError(f"Unexpected target shape: {targets.shape}")

if not all(np.isfinite(x).all() for x in [contexts, actions, targets]):
    raise ValueError("Dataset contains invalid values.")

# Normalize actions for more balanced conditioning.
action_mean = actions.mean(axis=0)
action_std = actions.std(axis=0)
action_std[action_std < 1e-8] = 1.0

normalized_actions = (actions - action_mean) / action_std

print("\nAction mean:", action_mean)
print("Action std:", action_std)

# --------------------------------
# 3. PyTorch dataset
# --------------------------------

class ActionDataset(Dataset):

    def __init__(self, contexts, actions, targets):
        self.contexts = torch.from_numpy(contexts)
        self.actions = torch.from_numpy(actions)
        self.targets = torch.from_numpy(targets)

    def __len__(self):
        return len(self.contexts)

    def __getitem__(self, index):
        return (
            self.contexts[index],
            self.actions[index],
            self.targets[index]
        )

dataset = ActionDataset(
    contexts,
    normalized_actions.astype(np.float32),
    targets
)

# 90% training, 10% validation
train_size = int(0.9 * len(dataset))
val_size = len(dataset) - train_size

generator = torch.Generator().manual_seed(42)

train_dataset, val_dataset = random_split(
    dataset,
    [train_size, val_size],
    generator=generator
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("\nTraining samples:", train_size)
print("Validation samples:", val_size)
print("Training batches per epoch:", len(train_loader))

# --------------------------------
# 4. Initialize DiT
# --------------------------------

model = ActionConditionedDiT(
    latent_dim=128,
    action_dim=4,
    hidden_dim=128,
    num_heads=4,
    num_layers=4
).to(DEVICE)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

loss_function = nn.MSELoss()

# --------------------------------
# 5. Diffusion scheduler
# --------------------------------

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

    return (
        torch.sqrt(alpha_bar) * original
        + torch.sqrt(1.0 - alpha_bar) * noise
    )

# --------------------------------
# 6. Training and validation
# --------------------------------

print("\nStarting full-dataset DiT training...\n", flush=True)

best_val_loss = float("inf")

for epoch in range(EPOCHS):

    model.train()
    total_train_loss = 0.0

    for batch_index, (context, action, target) in enumerate(train_loader):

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

        loss = loss_function(predicted_noise, noise)

        optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        total_train_loss += loss.item()

        if (batch_index + 1) % 20 == 0:
            print(
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Batch {batch_index + 1}/{len(train_loader)} | "
                f"Loss: {loss.item():.6f}",
                flush=True
            )

    average_train_loss = total_train_loss / len(train_loader)

    # Validation
    model.eval()
    total_val_loss = 0.0

    with torch.no_grad():

        for context, action, target in val_loader:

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

            total_val_loss += loss_function(
                predicted_noise,
                noise
            ).item()

    average_val_loss = total_val_loss / len(val_loader)

    if average_val_loss < best_val_loss:
        best_val_loss = average_val_loss

    print(
        f"\nEpoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {average_train_loss:.6f} | "
        f"Validation Loss: {average_val_loss:.6f}",
        flush=True
    )

    # Save progress after every epoch
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "latent_dim": 128,
            "action_dim": 4,
            "sequence_length": 4,
            "hidden_dim": 128,
            "num_heads": 4,
            "num_layers": 4,
            "timesteps": TIMESTEPS,
            "betas": betas.detach().cpu(),
            "action_mean": action_mean,
            "action_std": action_std,
            "epoch": epoch + 1,
            "train_loss": average_train_loss,
            "val_loss": average_val_loss
        },
        CHECKPOINT_PATH
    )

    print("Checkpoint saved:", CHECKPOINT_PATH, flush=True)

print("\nFULL-DATASET DiT TRAINING COMPLETED!")
print("Best validation loss:", best_val_loss)
print("Final checkpoint:", CHECKPOINT_PATH)