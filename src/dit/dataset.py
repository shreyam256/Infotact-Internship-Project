
import numpy as np
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]

LATENT_PATH = BASE_DIR / "src/dataset/processed/latent_representations.npy"
ACTION_PATH = BASE_DIR / "src/dataset/processed/actions.csv"

OUTPUT_DIR = BASE_DIR / "src/dataset/processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Number of previous frames
SEQUENCE_LENGTH = 4

# Load latent representations
latents = np.load(LATENT_PATH)

# Load action dataset
df = pd.read_csv(ACTION_PATH)

# Select trajectory 69
df = df[df["trajectory"] == 69].sort_values("frame_number")

action_columns = [
    "action_1",
    "action_2",
    "action_3",
    "action_4"
]

actions = df[action_columns].to_numpy(dtype=np.float32)

# Validate
if len(latents) != len(actions):
    raise ValueError(
        f"Mismatch: {len(latents)} latents and "
        f"{len(actions)} actions"
    )

# Prepare sequence samples
context_sequences = []
action_conditions = []
target_latents = []

for i in range(len(latents) - SEQUENCE_LENGTH):

    # Previous 4 latent frames
    context = latents[i:i + SEQUENCE_LENGTH]

    # Action associated with the final context frame
    action = actions[i + SEQUENCE_LENGTH - 1]

    # Next latent frame
    target = latents[i + SEQUENCE_LENGTH]

    context_sequences.append(context)
    action_conditions.append(action)
    target_latents.append(target)

# Convert to arrays
context_sequences = np.array(context_sequences, dtype=np.float32)
action_conditions = np.array(action_conditions, dtype=np.float32)
target_latents = np.array(target_latents, dtype=np.float32)

# Save dataset
np.savez_compressed(
    OUTPUT_DIR / "action_conditioned_dataset.npz",
    contexts=context_sequences,
    actions=action_conditions,
    targets=target_latents
)

print("Multi-frame action-conditioned dataset created!")
print("Previous frames:", context_sequences.shape)
print("Action conditions:", action_conditions.shape)
print("Target latents:", target_latents.shape)
print("Sequence length:", SEQUENCE_LENGTH)