import os
import numpy as np
import cv2
import pydicom
import nibabel as nib
import pandas as pd
from pathlib import Path
from typing import List, Tuple, Dict
import json

# ========================================
# 1. INFERENCE CONFIG (COPY 100%)
# ========================================
class InferenceConfig:
    image_size = 512
    num_slices = 512
    use_windowing = True

CFG = InferenceConfig()

# ========================================
# 2. DICOM WINDOWING FUNCTIONS (COPY 100%)
# ========================================
def apply_dicom_windowing(img: np.ndarray, window_center: float, window_width: float) -> np.ndarray:
    img_min = window_center - window_width // 2
    img_max = window_center + window_width // 2
    img = np.clip(img, img_min, img_max)
    img = (img - img_min) / (img_max - img_min + 1e-7)
    return (img * 255).astype(np.uint8)

def get_windowing_params(modality: str) -> tuple:
    windows = {'CT': (40, 80), 'CTA': (50, 350), 'MRA': (600, 1200), 'MRI': (40, 80)}
    return windows.get(modality, (40, 80))

# ========================================
# 3. SERIES PROCESSOR - ÁP DỤNG INFERENCE
# ========================================
class SeriesProcessor:
    def __init__(self, input_root: str, save_root: str, csv_path: str):
        self.input_root = Path(input_root)
        self.save_root = Path(save_root)
        self.csv_path = csv_path
        os.makedirs(self.save_root, exist_ok=True)
        self.df = pd.read_csv(csv_path)
        print(f"✅ Loaded CSV: {len(self.df)} rows")

    def load_series_list_from_csv(self, disease_location: str) -> List[str]:
        location_cols = [
            'Left Infraclinoid Internal Carotid Artery', 'Right Infraclinoid Internal Carotid Artery',
            'Left Supraclinoid Internal Carotid Artery', 'Right Supraclinoid Internal Carotid Artery',
            'Left Middle Cerebral Artery', 'Right Middle Cerebral Artery', 'Anterior Communicating Artery',
            'Left Anterior Cerebral Artery', 'Right Anterior Cerebral Artery', 'Left Posterior Communicating Artery',
            'Right Posterior Communicating Artery', 'Basilar Tip', 'Other Posterior Circulation'
        ]
        
        if disease_location == 'NO_DISEASE':
            filtered = self.df[self.df[location_cols].sum(axis=1) == 0]
        else:
            filtered = self.df[self.df[disease_location] == 1]
        
        return filtered["SeriesInstanceUID"].astype(str).unique().tolist()

    # 🔥 ÁP DỤNG process_dicom_series() LOGIC 100%
    def process_series(self, series_id: str) -> Tuple[np.ndarray, Dict]:
        series_path = self.input_root / series_id
        
        if not series_path.exists():
            return np.zeros((CFG.num_slices, CFG.image_size, CFG.image_size), dtype=np.uint8), {}
        
        all_filepaths = sorted([
            os.path.join(root, f) for root, _, files in os.walk(series_path) 
            for f in files if f.lower().endswith(('.dcm', '.dicom'))
        ])
        
        if len(all_filepaths) == 0:
            return np.zeros((CFG.num_slices, CFG.image_size, CFG.image_size), dtype=np.uint8), {}
        
        slices = []
        metadata = {}
        
        for i, filepath in enumerate(all_filepaths):
            try:
                ds = pydicom.dcmread(filepath, force=True)
                img = ds.pixel_array.astype(np.float32)
                
                # COLOR/MULTI-FRAME HANDLE
                if img.ndim == 3:
                    if img.shape[-1] == 3:
                        img = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
                    else:
                        img = img[:, :, 0]
                
                # METADATA FROM FIRST SLICE
                if i == 0:
                    metadata['modality'] = getattr(ds, 'Modality', 'CT')
                    try:
                        age_str = getattr(ds, 'PatientAge', '050Y')
                        age = int(''.join(filter(str.isdigit, age_str[:3])) or '50')
                        metadata['age'] = min(age, 100)
                    except:
                        metadata['age'] = 50
                    try:
                        sex = getattr(ds, 'PatientSex', 'M')
                        metadata['sex'] = 1 if sex == 'M' else 0
                    except:
                        metadata['sex'] = 0
                
                # RESCALE
                if hasattr(ds, 'RescaleSlope') and hasattr(ds, 'RescaleIntercept'):
                    img = img * ds.RescaleSlope + ds.RescaleIntercept
                
                # DYNAMIC WINDOWING
                if CFG.use_windowing:
                    window_center, window_width = get_windowing_params(metadata['modality'])
                    img = apply_dicom_windowing(img, window_center, window_width)
                else:
                    img_min, img_max = img.min(), img.max()
                    if img_max > img_min:
                        img = ((img - img_min) / (img_max - img_min) * 255).astype(np.uint8)
                    else:
                        img = np.zeros_like(img, dtype=np.uint8)
                
                # RESIZE
                img = cv2.resize(img, (CFG.image_size, CFG.image_size))
                slices.append(img)
                
            except Exception as e:
                print(f"Error {filepath}: {e}")
                continue
        
        # FIXED 32 SLICES
        if len(slices) == 0:
            volume = np.zeros((CFG.num_slices, CFG.image_size, CFG.image_size), dtype=np.uint8)
        else:
            volume = np.array(slices)
            if len(slices) > CFG.num_slices:
                indices = np.linspace(0, len(slices) - 1, CFG.num_slices).astype(int)
                volume = volume[indices]
            elif len(slices) < CFG.num_slices:
                pad_size = CFG.num_slices - len(slices)
                volume = np.pad(volume, ((0, pad_size), (0, 0), (0, 0)), mode='edge')
        
        return volume, metadata

    def save_nii(self, volume: np.ndarray, series_id: str, disease_location: str, metadata: Dict):
        folder_name = disease_location.replace(" ", "_").replace(",", "")
        folder = self.save_root / folder_name
        folder.mkdir(parents=True, exist_ok=True)
        
        # NII
        nii_path = folder / f"{series_id}.nii"
        nib.save(nib.Nifti1Image(volume, affine=np.eye(4)), nii_path)
        
        # # JSON METADATA
        # meta_path = folder / f"{series_id}_metadata.json"
        # with open(meta_path, 'w') as f:
        #     json.dump(metadata, f, indent=2)

    def run_for_location(self, disease_location: str, limit: int = None):
        print(f"\n🚀 PROCESSING {disease_location} - INFERENCE STYLE")
        print(f"📏 Fixed: (32, 512, 512) | Dynamic Windowing")
        
        series_list = self.load_series_list_from_csv(disease_location)
        if limit:
            series_list = series_list[:limit]
        
        summary = []
        for i, sid in enumerate(series_list, 1):
            print(f"[{i}/{len(series_list)}] {sid}")
            volume, metadata = self.process_series(sid)
            self.save_nii(volume, sid, disease_location, metadata)
            
            summary.append({
                'series': sid, 'shape': str(volume.shape),
                'age': metadata.get('age'), 'sex': metadata.get('sex'),
                'modality': metadata.get('modality')
            })
            print(f"   → {volume.shape} | {metadata['modality']} | {metadata['age']}y")
        
        # SAVE SUMMARY
        pd.DataFrame(summary).to_csv(
            self.save_root / f"{disease_location.replace(' ', '_')}_summary.csv", 
            index=False
        )
        print(f"\n✅ DONE! {len(summary)} series → (32,512,512)")

# ========================================
# RUN TEST
# ========================================
input_root = r"D:\VietRAD\rsna-intracranial-aneurysm-detection\series"
csv_path = r"D:\VietRAD\rsna-intracranial-aneurysm-detection\train.csv"
save_root = r"D:\VietRAD\rsna-intracranial-aneurysm-detection\PROCESSED_NII"

processor = SeriesProcessor(input_root, save_root, csv_path)
processor.run_for_location('Left Middle Cerebral Artery', limit=500)