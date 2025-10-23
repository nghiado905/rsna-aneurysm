import h5py
import nibabel as nib
import numpy as np
from pathlib import Path
from skimage.transform import resize

nii_dir = Path(r"D:\VietRAD\rsna-intracranial-aneurysm-detection\PROCESSED_NII\Basilar_Tip")
label_dir = Path(r"D:\VietRAD\rsna-intracranial-aneurysm-detection\segmentations")
out_train = Path(r"D:\VietRAD\rsna-intracranial-aneurysm-detection\h5_data\train")
out_val = Path(r"D:\VietRAD\rsna-intracranial-aneurysm-detection\h5_data\val")

out_train.mkdir(parents=True, exist_ok=True)
out_val.mkdir(parents=True, exist_ok=True)

nii_files = sorted(list(nii_dir.glob("*.nii")))
split_idx = int(0.8 * len(nii_files))

def fix_label_shape(label, raw_shape, name):
    # Nếu cần: transpose (512,512,Z) → (Z,512,512)
    if label.shape[::-1] == raw_shape:
        print(f"🔁 Transposing label axes for {name}")
        label = np.transpose(label, (2, 0, 1))
    
    # Nếu vẫn không khớp: resize cho đúng
    if label.shape != raw_shape:
        print(f"⚠️ Resizing label {name} from {label.shape} -> {raw_shape}")
        label = resize(label, raw_shape, order=0, preserve_range=True, anti_aliasing=False).astype(np.uint8)

    return label

for i, nii_path in enumerate(nii_files):
    name = nii_path.stem
    label_path = label_dir / f"{name}.nii"
    if not label_path.exists():
        print(f"🚫 Missing label for {name}")
        continue

    raw = nib.load(nii_path).get_fdata().astype(np.float32)
    label = nib.load(label_path).get_fdata().astype(np.uint8)

    label = fix_label_shape(label, raw.shape, name)

    subdir = out_train if i < split_idx else out_val
    h5_path = subdir / f"{name}.h5"
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("raw", data=raw)
        f.create_dataset("label", data=label)
    print(f"✅ Created {h5_path.name} | shape {raw.shape}")


import h5py
from pathlib import Path

path = Path(r"D:\VietRAD\rsna-intracranial-aneurysm-detection\h5_data\train")
for h5_path in path.glob("*.h5"):
    with h5py.File(h5_path, "r") as f:
        raw_shape = f["raw"].shape
        label_shape = f["label"].shape
        if raw_shape != label_shape:
            print(f"❌ {h5_path.name} | raw: {raw_shape}, label: {label_shape}")
