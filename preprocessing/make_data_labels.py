import os
import shutil
from pathlib import Path
import nibabel as nib

# ================================
# PATH CONFIG
# ================================
base_dir = Path(r"D:\VietRAD\rsna-intracranial-aneurysm-detection")
images_dir = base_dir / "PROCESSED_NII" / "Basilar_Tip"
labels_dir = base_dir / "segmentations"

# Thư mục đầu ra (chuẩn cho 3D U-Net)
output_dir = base_dir / "dataset_unet3d"
train_images_dir = output_dir / "images"
train_labels_dir = output_dir / "labels"

train_images_dir.mkdir(parents=True, exist_ok=True)
train_labels_dir.mkdir(parents=True, exist_ok=True)

# ================================
# GHÉP CẶP DỮ LIỆU
# ================================
nii_files = list(images_dir.glob("*.nii"))
print(f"🔍 Found {len(nii_files)} .nii in Basilar_Tip")

paired = 0
missing = 0

for nii_path in nii_files:
    series_id = nii_path.stem
    label_path = labels_dir / f"{series_id}.nii"

    if label_path.exists():
        # Copy vào thư mục mới (hoặc chỉ ghi đường dẫn)
        shutil.copy2(nii_path, train_images_dir / f"{series_id}.nii")
        shutil.copy2(label_path, train_labels_dir / f"{series_id}.nii")
        paired += 1
    else:
        missing += 1

print(f"✅ Paired {paired} volumes with segmentations.")
print(f"⚠️ Missing {missing} segmentations.")
print(f"📁 Output folders:")
print(f"   Images → {train_images_dir}")
print(f"   Labels → {train_labels_dir}")
import os
import nibabel as nib
from pathlib import Path

# ==============================
# THƯ MỤC DỮ LIỆU
# ==============================
data_dir = Path(r"D:\VietRAD\rsna-intracranial-aneurysm-detection\PROCESSED_NII\Basilar_Tip")
label_dir = Path(r"D:\VietRAD\rsna-intracranial-aneurysm-detection\segmentations")

nii_files = list(data_dir.glob("*.nii"))
print(f"🔍 Found {len(nii_files)} NIfTI files")

# ==============================
# KIỂM TRA SHAPE
# ==============================
for i, nii_path in enumerate(nii_files[:5]):  # chỉ xem trước 5 file đầu
    nii = nib.load(nii_path)
    arr = nii.get_fdata()
    print(f"{i+1:02d}. {nii_path.name}")
    print(f"   ➤ shape: {arr.shape}")
    print(f"   ➤ dtype: {arr.dtype}\n")

print("✅ Done.")


import h5py, nibabel as nib, numpy as np
from pathlib import Path
import shutil

nii_dir = Path(r"D:\VietRAD\rsna-intracranial-aneurysm-detection\PROCESSED_NII\Basilar_Tip")
label_dir = Path(r"D:\VietRAD\rsna-intracranial-aneurysm-detection\segmentations")
out_train = Path(r"D:\VietRAD\rsna-intracranial-aneurysm-detection\h5_data\train")
out_val = Path(r"D:\VietRAD\rsna-intracranial-aneurysm-detection\h5_data\val")

out_train.mkdir(parents=True, exist_ok=True)
out_val.mkdir(parents=True, exist_ok=True)

nii_files = sorted(list(nii_dir.glob("*.nii")))
split_idx = int(0.8 * len(nii_files))

for i, nii_path in enumerate(nii_files):
    name = nii_path.stem
    label_path = label_dir / f"{name}.nii"
    if not label_path.exists():
        continue

    raw = nib.load(nii_path).get_fdata().astype(np.float32)
    label = nib.load(label_path).get_fdata().astype(np.uint8)

    subdir = out_train if i < split_idx else out_val
    h5_path = subdir / f"{name}.h5"
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("raw", data=raw)
        f.create_dataset("label", data=label)
    print(f"✅ Created {h5_path.name} in {subdir.name}")

