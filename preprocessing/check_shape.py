import h5py
import nibabel as nib
import numpy as np
from pathlib import Path
path = Path(r"D:\VietRAD\rsna-intracranial-aneurysm-detection\h5_data\train")
for h5_path in path.glob("*.h5"):
    with h5py.File(h5_path, "r") as f:
        raw_shape = f["raw"].shape
        label_shape = f["label"].shape
        if raw_shape != label_shape:
            print(f"❌ {h5_path.name} | raw: {raw_shape}, label: {label_shape}")
