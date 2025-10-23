import dash
from dash import dcc, html, Output, Input, State
import plotly.graph_objects as go
import numpy as np
from skimage import measure
import nibabel as nib
import pydicom
import os
import base64
from io import BytesIO
from PIL import Image
from pathlib import Path
import pandas as pd
import warnings
from functools import lru_cache
import threading
from concurrent.futures import ThreadPoolExecutor
warnings.filterwarnings('ignore')

# ========================================
# GLOBAL CACHE + OPTIMIZED CONFIG
# ========================================
BASE_DIR = r"D:\VietRAD\rsna-intracranial-aneurysm-detection"
SERIES_DIR = Path(BASE_DIR) / "series"
PROCESSED_DIR = Path(BASE_DIR) / "PROCESSED_NII"
CSV_PATH = Path(BASE_DIR) / "train.csv"

# CACHE
DATA_CACHE = {}  # {series_id: data}
IMAGE_CACHE = {}  # { (series_id, slice_idx, window): base64 }
NII_CACHE = {}   # {series_id: mesh_data}
LOCK = threading.Lock()

# LOAD CSV ONCE
df = pd.read_csv(CSV_PATH)
print(f"✅ LOADED CSV: {len(df)} rows")

LOCATIONS = [
    'Left Infraclinoid Internal Carotid Artery', 'Right Infraclinoid Internal Carotid Artery',
    'Left Supraclinoid Internal Carotid Artery', 'Right Supraclinoid Internal Carotid Artery',
    'Left Middle Cerebral Artery', 'Right Middle Cerebral Artery', 
    'Anterior Communicating Artery', 'Left Anterior Cerebral Artery', 
    'Right Anterior Cerebral Artery', 'Left Posterior Communicating Artery',
    'Right Posterior Communicating Artery', 'Basilar Tip', 'Other Posterior Circulation'
]

# PRE-COMPUTE SERIES LISTS
SERIES_BY_LOCATION = {}
for loc in ['NO_DISEASE'] + LOCATIONS:
    if loc == 'NO_DISEASE':
        filtered = df[df[LOCATIONS].sum(axis=1) == 0]
    else:
        filtered = df[df[loc] == 1]
    all_series = filtered["SeriesInstanceUID"].astype(str).tolist()
    
    folder_name = loc.replace(" ", "_").replace(",", "").replace("/", "_") if loc != 'NO_DISEASE' else 'NO_DISEASE'
    folder = PROCESSED_DIR / folder_name
    nii_series = [f.stem for f in folder.glob("*.nii")] if folder.exists() else []
    
    SERIES_BY_LOCATION[loc] = [s for s in all_series[:20] if s in nii_series]
    print(f"✅ {loc}: {len(SERIES_BY_LOCATION[loc])} series")

# THREAD POOL
executor = ThreadPoolExecutor(max_workers=2)

# ========================================
# OPTIMIZED LOAD FUNCTIONS (CACHED + ASYNC)
# ========================================
@lru_cache(maxsize=50)
def get_series_list_cached(location):
    """Pre-computed cached"""
    return SERIES_BY_LOCATION.get(location, [])

def load_dicom_cached(series_id):
    """Thread-safe cached DICOM loader"""
    with LOCK:
        if series_id in DATA_CACHE:
            return DATA_CACHE[series_id]
    
    series_path = SERIES_DIR / series_id
    if not series_path.exists():
        return None
    
    try:
        # FAST LOAD - only paths first
        files = [f for f in os.listdir(series_path) if f.endswith('.dcm')]
        if len(files) == 0:
            return None
        
        # Load in parallel
        def load_slice(file):
            return pydicom.dcmread(os.path.join(series_path, file))
        
        slices = list(executor.map(load_slice, files))
        slices = [s for s in slices if hasattr(s, 'ImagePositionPatient')]
        slices.sort(key=lambda x: float(x.ImagePositionPatient[2]))
        
        dicom_arrays = [s.pixel_array.astype(np.float32) for s in slices]
        z_positions = [float(s.ImagePositionPatient[2]) for s in slices]
        
        data = (
            dicom_arrays, 
            z_positions, 
            float(slices[0].SliceThickness), 
            list(map(float, slices[0].PixelSpacing)), 
            slices[0].PatientID
        )
        
        DATA_CACHE[series_id] = data
        return data
        
    except Exception as e:
        print(f"❌ DICOM Error {series_id}: {e}")
        return None

def load_nii_cached(series_id, location):
    """Cached NIfTI loader"""
    cache_key = f"{series_id}_{location}"
    if cache_key in NII_CACHE:
        return NII_CACHE[cache_key]
    
    folder_name = location.replace(" ", "_").replace(",", "").replace("/", "_")
    nii_folder = PROCESSED_DIR / folder_name
    nii_path = nii_folder / f"{series_id}.nii"
    
    if not nii_path.exists():
        return None
    
    try:
        nii = nib.load(nii_path)
        volume = nii.get_fdata()
        volume_norm = (volume - np.min(volume)) / (np.max(volume) - np.min(volume) + 1e-7)
        
        # PRE-COMPUTE ALL MARCHING CUBES
        verts1, faces1, _, _ = measure.marching_cubes(volume_norm, 0.3)
        verts2, faces2, _, _ = measure.marching_cubes(volume_norm, 0.5)
        verts3, faces3, _, _ = measure.marching_cubes(volume_norm, 0.7)
        
        data = ((verts1, faces1), (verts2, faces2), (verts3, faces3), volume.shape[0])
        NII_CACHE[cache_key] = data
        return data
        
    except Exception as e:
        print(f"❌ NIfTI Error {series_id}: {e}")
        return None

# ========================================
# ULTRA-FAST IMAGE GENERATION (CACHED)
# ========================================
@lru_cache(maxsize=1000)
def generate_image_cached(series_id, slice_idx, window_width):
    """Cached image generation"""
    dicom_data = load_dicom_cached(series_id)
    if not dicom_data:
        return ""
    
    dicom_arrays, _, _, _, _ = dicom_data
    if slice_idx >= len(dicom_arrays):
        return ""
    
    return dicom_to_png_base64(dicom_arrays[slice_idx], 40, window_width)

def dicom_to_png_base64(img_array, window_center=40, window_width=400):
    """Optimized image conversion"""
    window_low = window_center - window_width // 2
    window_high = window_center + window_width // 2
    img_clipped = np.clip(img_array, window_low, window_high)
    img_normalized = (img_clipped - window_low) / (window_high - window_low)
    img_8bit = (img_normalized * 255).astype(np.uint8)
    
    pil_img = Image.fromarray(img_8bit, mode='L')
    buffer = BytesIO()
    pil_img.save(buffer, format='PNG', optimize=True)  # OPTIMIZED PNG
    return f"data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}"

# ========================================
# DASH APP
# ========================================
app = dash.Dash(__name__)

app.layout = html.Div([
    # HEADER
    html.H1("🔍🩻 RSNA ANEURYSM VIEWER - ULTRA FAST", 
            style={'textAlign': 'center', 'color': 'white', 'margin': '20px 0'}),
    
    # SEARCH PANEL
    html.Div([
        html.Div([
            html.Label("📍 Chọn Vị Trí:", style={'color': 'white', 'fontSize': '16px'}),
            dcc.Dropdown(
                id='location-dropdown',
                options=[{'label': 'NO DISEASE', 'value': 'NO_DISEASE'}] + [{'label': loc, 'value': loc} for loc in LOCATIONS],
                value='Basilar Tip',
                style={'width': '100%'}
            )
        ], style={'width': '48%', 'display': 'inline-block'}),
        
        html.Div([
            html.Label("📁 Chọn Series:", style={'color': 'white', 'fontSize': '16px'}),
            dcc.Dropdown(id='series-dropdown', placeholder="Chọn Location trước...", style={'width': '100%'})
        ], style={'width': '48%', 'display': 'inline-block'})
    ], style={'padding': '20px', 'backgroundColor': '#1a1a1a', 'margin': '10px', 'borderRadius': '10px'}),
    
    # VIEW MODE
    html.Div([
        dcc.RadioItems(
            id='view-mode',
            options=[{'label': '📸 2D (10 Slices)', 'value': '2d'}, {'label': '🧠 3D', 'value': '3d'}],
            value='2d',
            labelStyle={'display': 'inline-block', 'color': 'white', 'fontSize': '18px', 'margin': '0 20px'}
        )
    ], style={'textAlign': 'center', 'backgroundColor': '#1a1a1a', 'padding': '15px', 'margin': '10px'}),
    
    # SPLIT LAYOUT
    html.Div(style={'display': 'flex', 'gap': '20px', 'padding': '20px', 'backgroundColor': '#0d1117', 'borderRadius': '10px', 'margin': '10px'}, children=[
        # LEFT: IMAGE
        html.Div(id='image-panel', style={'flex': '2', 'backgroundColor': '#1a1a1a', 'borderRadius': '10px', 'padding': '20px', 'minHeight': '700px'}),
        # RIGHT: METADATA
        html.Div(id='metadata-panel', style={'flex': '1', 'backgroundColor': '#161b22', 'borderRadius': '10px', 'padding': '20px', 'minHeight': '700px'})
    ])
], style={'backgroundColor': 'black', 'padding': '20px', 'fontFamily': 'monospace'})

# ========================================
# ULTRA-FAST CALLBACKS
# ========================================
@app.callback(Output('series-dropdown', 'options'), [Input('location-dropdown', 'value')])
def update_series_dropdown(location):
    return [{'label': f"{s[:20]}...", 'value': s} for s in get_series_list_cached(location)]

@app.callback([Output('image-panel', 'children'), Output('metadata-panel', 'children')],
              [Input('series-dropdown', 'value'), Input('view-mode', 'value'), Input('location-dropdown', 'value')])
def update_split_content(series_id, view_mode, location):
    if not series_id:
        return (html.Div("📁 Chọn Series!", style={'textAlign': 'center', 'color': 'lightgray', 'padding': '50px'}), 
                html.Div())
    
    # LOAD CACHED DATA
    dicom_data = load_dicom_cached(series_id)
    nii_data = load_nii_cached(series_id, location)
    num_slices_2d = len(dicom_data[0]) if dicom_data else 0
    num_slices_3d = nii_data[-1] if nii_data else 0
    patient_id = dicom_data[4] if dicom_data else "N/A"
    
    # 2D PANEL
    if view_mode == '2d' and dicom_data:
        image_panel = html.Div([
            html.Div([html.Label("🎯 Slice (1-10):", style={'color': 'white'}), 
                     dcc.Slider(id='slice-slider', min=0, max=9, value=5, step=1, 
                               marks={i: str(i+1) for i in range(0, 10, 2)})], 
                     style={'marginBottom': '20px'}),
            html.Div([html.Label("🖥️ Window:", style={'color': 'white'}), 
                     dcc.Slider(id='window-slider', min=100, max=2000, value=400, step=50)], 
                     style={'marginBottom': '20px'}),
            html.Div([html.Img(id='main-image', style={'width': '100%', 'maxWidth': '600px', 'border': '2px solid #00ff88', 'borderRadius': '5px', 'margin': '0 auto'}),
                     html.Div(id='image-title', style={'color': '#00ff88', 'fontSize': '18px', 'textAlign': 'center', 'marginTop': '10px'})], 
                     style={'textAlign': 'center'})
        ])
    elif view_mode == '3d' and nii_data:
        image_panel = html.Div([dcc.Graph(id='3d-brain', style={'height': '650px'})])
    else:
        image_panel = html.Div(f"❌ No {view_mode.upper()} Data", style={'color': 'red', 'textAlign': 'center', 'padding': '50px'})
    
    # METADATA
    metadata_panel = html.Div([
        html.H3(f"📋 {location}", style={'color': 'lightgreen'}),
        html.P(f"💾 Series: {series_id[:30]}..."),
        html.P(f"📸 2D: {num_slices_2d} slices"),
        html.P(f"🧠 3D: {num_slices_3d} slices"),
        html.P(f"👤 Patient: {patient_id}"),
        html.P("⚡ ULTRA FAST MODE", style={'color': '#00ff88'})
    ], style={'color': 'white'})
    
    return image_panel, metadata_panel

# ULTRA FAST IMAGE UPDATE
@app.callback([Output('main-image', 'src'), Output('image-title', 'children')],
              [Input('slice-slider', 'value'), Input('window-slider', 'value'), Input('series-dropdown', 'value')])
def update_2d_image(slider_value, window_width, series_id):
    if not series_id:
        return "", ""
    
    dicom_data = load_dicom_cached(series_id)
    if not dicom_data:
        return "", ""
    
    dicom_arrays, z_positions, _, _, _ = dicom_data
    total_slices = len(dicom_arrays)
    indices = np.linspace(0, total_slices-1, 10, dtype=int)
    real_slice_idx = indices[slider_value]
    
    # CACHED IMAGE
    img_src = generate_image_cached(series_id, real_slice_idx, window_width)
    title = f"📸 SLICE {real_slice_idx+1}/{total_slices} | Z={z_positions[real_slice_idx]:.1f}mm"
    return img_src, title

# FAST 3D
@app.callback(Output('3d-brain', 'figure'), [Input('series-dropdown', 'value'), Input('location-dropdown', 'value')])
def update_3d_brain(series_id, location):
    if not series_id:
        return go.Figure()
    
    nii_data = load_nii_cached(series_id, location)
    if not nii_data:
        fig = go.Figure()
        fig.add_annotation(text="❌ No 3D Data")
        return fig
    
    (v1, f1), (v2, f2), (v3, f3) = nii_data[:-1]
    
    fig = go.Figure()
    fig.add_trace(go.Mesh3d(x=v1[:,0], y=v1[:,1], z=v1[:,2], i=f1[:,0], j=f1[:,1], k=f1[:,2], color='cyan', opacity=0.6))
    fig.add_trace(go.Mesh3d(x=v2[:,0], y=v2[:,1], z=v2[:,2], i=f2[:,0], j=f2[:,1], k=f2[:,2], color='red', opacity=0.8))
    fig.add_trace(go.Mesh3d(x=v3[:,0], y=v3[:,1], z=v3[:,2], i=f3[:,0], j=f3[:,1], k=f3[:,2], color='yellow', opacity=1.0))
    
    fig.update_layout(scene=dict(bgcolor='black'), paper_bgcolor='black', font_color='white', margin=dict(l=0,r=0,t=0,b=0))
    return fig

# ========================================
# RUN
# ========================================
if __name__ == '__main__':
    print("\n🚀 RSNA VIEWER - ULTRA FAST (Cached + Async)")
    print("📱 http://127.0.0.1:8050")
    app.run(debug=False, host='127.0.0.1', port=8050, threaded=True)
    