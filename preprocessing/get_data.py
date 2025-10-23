# --- 4. DICOM Processing Functions ---
import numpy as np 
import os
import sys
import gc
import json
import shutil
import warnings
from pathlib import Path
import pydicom
import cv2
from typing import List, Dict, Optional, Tuple
# This function applies DICOM windowing to a single image array.

# --- 2. Constants and Configuration ---

# --- Competition Constants ---
# The name of the column that contains the unique identifier for each DICOM series.
ID_COL = 'SeriesInstanceUID'
# A list of all 14 target labels that the model must predict.
LABEL_COLS = [
    'Left Infraclinoid Internal Carotid Artery', 'Right Infraclinoid Internal Carotid Artery',
    'Left Supraclinoid Internal Carotid Artery', 'Right Supraclinoid Internal Carotid Artery',
    'Left Middle Cerebral Artery', 'Right Middle Cerebral Artery', 'Anterior Communicating Artery',
    'Left Anterior Cerebral Artery', 'Right Anterior Cerebral Artery', 'Left Posterior Communicating Artery',
    'Right Posterior Communicating Artery', 'Basilar Tip', 'Other Posterior Circulation', 'Aneurysm Present',
]

# --- Model Selection ---
# This variable allows for easy switching between different inference strategies.
# Options: 'tf_efficientnetv2_s', 'convnext_small', 'swin_small_patch4_window7_224', or 'ensemble'.
SELECTED_MODEL = 'ensemble' 

# --- Model Paths Configuration ---
# A dictionary mapping model names to their file paths.
# These paths point to pre-trained model weights that must be added as a Kaggle Dataset.
MODEL_PATHS = {
    'tf_efficientnetv2_s': r'D:\VietRAD\rsna-intracranial-aneurysm-detection\models\models\tf_efficientnetv2_s_fold0_best.pth',
    'convnext_small': r'D:\VietRAD\rsna-intracranial-aneurysm-detection\models\models\convnext_small_fold0_best.pth',
    'swin_small_patch4_window7_224': r'D:\VietRAD\rsna-intracranial-aneurysm-detection\models\models\swin_small_patch4_window7_224_fold0_best.pth'
}

# --- Inference Configuration Class ---
# This class holds all settings related to the inference process.
class InferenceConfig:
    # The currently selected model or strategy.
    model_selection = SELECTED_MODEL
    # A boolean flag indicating whether to use the ensemble of all models.
    use_ensemble = (SELECTED_MODEL == 'ensemble')
    
    # Default model settings. These will be updated with values from the model checkpoint file.
    image_size = 512
    num_slices = 32
    use_windowing = True
    
    # Settings for the inference process itself.
    batch_size = 1
    use_amp = True # Use Automatic Mixed Precision for faster inference.
    use_tta = True # Use Test-Time Augmentation for improved accuracy.
    tta_transforms = 4 # Number of TTA views to use (original + 3 augmented).
    
    # Weights for each model if using the ensemble strategy.
    # These weights are typically determined through experimentation on a validation set.
    ensemble_weights = {
        'tf_efficientnetv2_s': 0.4,
        'convnext_small': 0.3,
        'swin_small_patch4_window7_224': 0.3
    }

# Create an instance of the configuration class to be used globally.
CFG = InferenceConfig()
def apply_dicom_windowing(img: np.ndarray, window_center: float, window_width: float) -> np.ndarray:
    """Apply DICOM windowing to convert HU values to an 8-bit grayscale range."""
    # Calculate the lower and upper bounds of the HU window.
    img_min = window_center - window_width // 2
    img_max = window_center + window_width // 2
    # Clip the image array to these bounds.
    img = np.clip(img, img_min, img_max)
    # Linearly scale the clipped values to the [0, 1] range.
    img = (img - img_min) / (img_max - img_min + 1e-7) # Add epsilon to avoid division by zero.
    # Scale to [0, 255] and convert to an 8-bit unsigned integer type.
    return (img * 255).astype(np.uint8)

# This function returns standard windowing parameters for different imaging modalities.
def get_windowing_params(modality: str) -> Tuple[float, float]:
    """Get appropriate windowing parameters (center, width) for different modalities."""
    # A dictionary mapping modality to its typical window settings for brain scans.
    windows = { 'CT': (40, 80), 'CTA': (50, 350), 'MRA': (600, 1200), 'MRI': (40, 80) }
    # Return the parameters for the given modality, or default to CT settings if unknown.
    return windows.get(modality, (40, 80))

# This is the main function to process a full DICOM series from a folder.
def process_dicom_series(series_path: str) -> Tuple[np.ndarray, Dict]:
    """Loads all DICOM files in a series, processes them into a 3D volume, and extracts metadata."""
    # Convert the string path to a Path object for easier manipulation.
    series_path = Path(series_path)
    
    # Recursively find all files ending with '.dcm' in the series directory.
    all_filepaths = [os.path.join(root, file) for root, _, files in os.walk(series_path) for file in files if file.endswith('.dcm')]
    # Sort the file paths to ensure correct slice order.
    all_filepaths.sort()
    
    # If no DICOM files are found, return a default empty volume and metadata.
    if len(all_filepaths) == 0:
        volume = np.zeros((CFG.num_slices, CFG.image_size, CFG.image_size), dtype=np.uint8)
        metadata = {'age': 50, 'sex': 0, 'modality': 'CT'}
        return volume, metadata
    
    # Initialize a list to hold the processed 2D slices and a dictionary for metadata.
    slices = []
    metadata = {}
    
    # Loop through each DICOM file in the series.
    for i, filepath in enumerate(all_filepaths):
        try:
            # Read the DICOM file using pydicom.
            ds = pydicom.dcmread(filepath, force=True)
            # Get the pixel data as a numpy array.
            img = ds.pixel_array.astype(np.float32)
            
            # Handle cases where the image might have multiple frames or be in color.
            if img.ndim == 3:
                if img.shape[-1] == 3: # If it's a color image
                    img = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
                else: # If it's a multi-frame grayscale
                    img = img[:, :, 0]
            
            # Extract metadata only from the first slice to ensure consistency.
            if i == 0:
                metadata['modality'] = getattr(ds, 'Modality', 'CT') # Default to CT if modality is missing.
                try: # Safely extract and parse patient age.
                    age_str = getattr(ds, 'PatientAge', '050Y')
                    age = int(''.join(filter(str.isdigit, age_str[:3])) or '50')
                    metadata['age'] = min(age, 100) # Cap age at 100.
                except:
                    metadata['age'] = 50 # Default age if parsing fails.
                try: # Safely extract and encode patient sex.
                    sex = getattr(ds, 'PatientSex', 'M')
                    metadata['sex'] = 1 if sex == 'M' else 0
                except:
                    metadata['sex'] = 0 # Default sex if parsing fails.
            
            # Apply rescale slope and intercept if they exist in the DICOM tags.
            if hasattr(ds, 'RescaleSlope') and hasattr(ds, 'RescaleIntercept'):
                img = img * ds.RescaleSlope + ds.RescaleIntercept
            
            # Apply windowing to the image.
            if CFG.use_windowing:
                window_center, window_width = get_windowing_params(metadata['modality'])
                img = apply_dicom_windowing(img, window_center, window_width)
            else: # Fallback to simple min-max normalization if windowing is disabled.
                img_min, img_max = img.min(), img.max()
                if img_max > img_min:
                    img = ((img - img_min) / (img_max - img_min) * 255).astype(np.uint8)
                else:
                    img = np.zeros_like(img, dtype=np.uint8)
            
            # Resize the 2D slice to the target image size.
            img = cv2.resize(img, (CFG.image_size, CFG.image_size))
            # Add the processed slice to our list.
            slices.append(img)
            
        except Exception as e:
            # Print an error message if a file fails to process and continue.
            print(f"Error processing {filepath}: {e}")
            continue
    
    # Convert the list of slices into a 3D numpy array (volume).
    if len(slices) == 0:
        volume = np.zeros((CFG.num_slices, CFG.image_size, CFG.image_size), dtype=np.uint8)
    else:
        volume = np.array(slices)
        # Sample a fixed number of slices from the volume to ensure consistent depth.
        if len(slices) > CFG.num_slices:
            # If there are more slices than needed, sample equidistantly.
            indices = np.linspace(0, len(slices) - 1, CFG.num_slices).astype(int)
            volume = volume[indices]
        elif len(slices) < CFG.num_slices:
            # If there are fewer slices, pad the volume to the required depth.
            pad_size = CFG.num_slices - len(slices)
            volume = np.pad(volume, ((0, pad_size), (0, 0), (0, 0)), mode='edge')
    
    # Return the final processed volume and its metadata.
    return volume, metadata


path = r'D:\VietRAD\rsna-intracranial-aneurysm-detection\series\1.2.826.0.1.3680043.8.498.98864623112674424743935783270190361561'

volume,medata = process_dicom_series(path)

print(volume.shape,medata)