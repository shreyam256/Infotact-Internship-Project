
import sys
from pathlib import Path

import cv2

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR / "src" / "dit"))

from inference import WorldForgeInference

OUTPUT_DIR = BASE_DIR / "outputs" / "generated_sequence"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

engine = WorldForgeInference()

actions = (
    ["MOVE_FORWARD"] * 10
    + ["TURN_LEFT"] * 5
    + ["MOVE_FORWARD"] * 10
    + ["TURN_RIGHT"] * 5
)

video_path = OUTPUT_DIR / "worldforge_generated.mp4"
writer = cv2.VideoWriter(
    str(video_path),
    cv2.VideoWriter_fourcc(*"mp4v"),
    10,
    (64, 64)
)

for index, action in enumerate(actions):
    frame = engine.generate_frame(action)

    frame_path = OUTPUT_DIR / f"frame_{index:03d}.png"
    cv2.imwrite(
        str(frame_path),
        cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    )

    writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    print(f"Generated frame {index + 1}/30 | Action: {action}")

writer.release()

print("\n30-frame generation completed!")
print("Video saved:", video_path)