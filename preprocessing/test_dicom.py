import pydicom

path = r'D:\VietRAD\rsna-intracranial-aneurysm-detection\series\1.2.826.0.1.3680043.8.498.10004044428023505108375152878107656647\1.2.826.0.1.3680043.8.498.10124807242473374136099471315028464450.dcm'
ds = pydicom.dcmread(path)
print("Patient ID:", ds.PatientID)
print("Study Date:", ds.StudyDate)
print("Slice Thickness:", ds.SliceThickness)
print("Pixel Spacing:", ds.PixelSpacing)
print("Image Position:", ds.ImagePositionPatient)

#Slice -> 3D

import os
import pydicom
import numpy as np

folder = r"D:\VietRAD\rsna-intracranial-aneurysm-detection\series\1.2.826.0.1.3680043.8.498.10004044428023505108375152878107656647"
slices = [pydicom.dcmread(os.path.join(folder, f)) for f in os.listdir(folder)]

# Lọc bỏ file lỗi và sắp xếp theo vị trí z
slices = [s for s in slices if hasattr(s, 'ImagePositionPatient')]
slices.sort(key=lambda x: float(x.ImagePositionPatient[2]))

# Lấy các thông tin spacing
thickness = float(slices[0].SliceThickness)
spacing = list(map(float, slices[0].PixelSpacing)) + [thickness]

print("Voxel spacing (dy, dx, dz):", spacing)

# Ghép tất cả các lát thành khối 3D
volume = np.stack([s.pixel_array for s in slices])

print("3D shape:", volume.shape)  # (num_slices, height, width)

import matplotlib.pyplot as plt

# Hiển thị một vài lát cắt ở giữa thể tích
num_slices = volume.shape[0]
for i in [num_slices//4, num_slices//2, 3*num_slices//4]:
    plt.figure(figsize=(5,5))
    plt.imshow(volume[i], cmap='gray')
    plt.title(f"Slice {i}/{num_slices}")
    plt.axis('off')
    plt.show()
    
    
from skimage import measure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# Chuẩn hóa dữ liệu về khoảng [0,1] để hiển thị
volume_norm = (volume - np.min(volume)) / (np.max(volume) - np.min(volume))

# Tạo bề mặt 3D (isosurface)
verts, faces, normals, values = measure.marching_cubes(volume_norm, level=0.5)

# Vẽ 3D bằng matplotlib
fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot(111, projection='3d')

mesh = Poly3DCollection(verts[faces], alpha=0.1)
mesh.set_facecolor('gray')
ax.add_collection3d(mesh)

# Đặt tỉ lệ trục
ax.set_xlim(0, volume.shape[2])
ax.set_ylim(0, volume.shape[1])
ax.set_zlim(0, volume.shape[0])

plt.title("3D Volume Reconstruction")
plt.tight_layout()
plt.show()
