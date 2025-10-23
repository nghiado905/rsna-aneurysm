# import nibabel as nib
# import numpy as np
# import matplotlib.pyplot as plt

# # ---- Đường dẫn file nhãn ----
# label_path = r"D:\VietRAD\rsna-intracranial-aneurysm-detection\segmentations\1.2.826.0.1.3680043.8.498.10035643165968342618460849823699311381_cowseg.nii"

# # ---- Đọc file ----
# img = nib.load(label_path)
# header = img.header
# print("Shape:", img.shape)
# print("Voxel dimensions (mm):", header.get_zooms())
# print("Datatype:", header.get_data_dtype())

import os
import nibabel as nib
import matplotlib.pyplot as plt

# 🔹 ĐÚNG: Tìm file .nii trong processed_volumes_test
processed_folder = r"D:\VietRAD\rsna-intracranial-aneurysm-detection\PROCESSED_NII\Basilar_Tip"
series_name = "1.2.826.0.1.3680043.8.498.10425179756637431399195936388692294756"

# Tìm file .nii
nii_files = [f for f in os.listdir(processed_folder) if series_name in f and f.endswith('.nii')]
nii_path = os.path.join(processed_folder, nii_files[0])

print(f"✅ Đọc file: {nii_path}")

# Load NIfTI
nii = nib.load(nii_path)
volume = nii.get_fdata()
# Hiển thị middle slice
middle_slice = volume.shape[0] // 2
plt.figure(figsize=(8, 8))
plt.imshow(volume[middle_slice], cmap='gray')
plt.title(f'Middle Slice {middle_slice}/{volume.shape[0]-1}')
plt.colorbar()
plt.axis('off')
plt.show()

print(f"✅ Shape: {volume.shape}")