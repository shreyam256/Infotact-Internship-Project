
import numpy as np
import pandas as pd
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parents[2]

LATENT_PATH = BASE_DIR / "src/dataset/processed/latent_representations_all.npy"
ACTION_PATH = BASE_DIR / "src/dataset/processed/actions.csv"
OUTPUT_PATH = BASE_DIR / "src/dataset/processed/action_conditioned_dataset_all.npz"

CONTEXT_LENGTH = 4
LATENT_DIM = 128
ACTION_DIM = 4
FRAMES_PER_TRAJECTORY = 30

print("Loading latent representations...")

latents = np.load(LATENT_PATH)

print("Latent shape:", latents.shape)

if latents.shape != (256, 30, LATENT_DIM):
    raise ValueError(f"Unexpected latent shape: {latents.shape}")

print("\nLoading robot actions...")

df = pd.read_csv(ACTION_PATH)

required_columns = [
    "trajectory",
    "frame_number",
    "action_1",
    "action_2",
    "action_3",
    "action_4"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing column: {column}")

contexts = []
actions = []
targets = []

print("\nBuilding action-conditioned samples...")

for trajectory_id in range(1, 257):

    trajectory_df = df[
        df["trajectory"] == trajectory_id
    ].sort_values("frame_number")

    if len(trajectory_df) != FRAMES_PER_TRAJECTORY:
        raise ValueError(
            f"Trajectory {trajectory_id} has "
            f"{len(trajectory_df)} action rows instead of 30"
        )

    frame_numbers = trajectory_df["frame_number"].to_numpy()

    if not np.array_equal(frame_numbers, np.arange(30)):
        raise ValueError(
            f"Incorrect frame numbers in trajectory {trajectory_id}"
        )

    trajectory_actions = trajectory_df[
        ["action_1", "action_2", "action_3", "action_4"]
    ].to_numpy(dtype=np.float32)

    if not np.isfinite(trajectory_actions).all():
        raise ValueError(
            f"Non-finite actions in trajectory {trajectory_id}"
        )

    trajectory_latents = latents[trajectory_id - 1]

    # Four previous latent frames + action + next latent target
    for i in range(FRAMES_PER_TRAJECTORY - CONTEXT_LENGTH):

        contexts.append(
            trajectory_latents[i:i + CONTEXT_LENGTH]
        )

        # Action associated with the final context frame
        actions.append(
            trajectory_actions[i + CONTEXT_LENGTH - 1]
        )

        targets.append(
            trajectory_latents[i + CONTEXT_LENGTH]
        )

contexts = np.asarray(contexts, dtype=np.float32)
actions = np.asarray(actions, dtype=np.float32)
targets = np.asarray(targets, dtype=np.float32)

# Final validation
expected_samples = 256 * 26

if len(contexts) != expected_samples:
    raise ValueError(
        f"Expected {expected_samples} samples, got {len(contexts)}"
    )

if not (
    np.isfinite(contexts).all()
    and np.isfinite(actions).all()
    and np.isfinite(targets).all()
):
    raise ValueError("Dataset contains NaN or infinite values")

# Save dataset
np.savez_compressed(
    OUTPUT_PATH,
    contexts=contexts,
    actions=actions,
    targets=targets
)

print("\nDATASET CREATED SUCCESSFULLY")
print("Contexts shape:", contexts.shape)
print("Actions shape:", actions.shape)
print("Targets shape:", targets.shape)
print("Total samples:", len(contexts))
print("Saved to:", OUTPUT_PATH)