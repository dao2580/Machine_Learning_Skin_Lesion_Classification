import cv2
import numpy as np
from pathlib import Path

# lấy 1 file npz bất kỳ
npz_path = next(Path("step2_outputs/train/ab_norm_npz").glob("*.npz"))
data = np.load(npz_path)

ab = data["ab_norm"]

print("ab shape:", ab.shape)   # (H, W, 2)
