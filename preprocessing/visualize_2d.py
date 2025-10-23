import dash
from dash import dcc, html, Output, Input
import plotly.graph_objects as go
import numpy as np
import pydicom
import os
import base64
from io import BytesIO
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

# ========================================
# LOAD DICOM SERIES
# ========================================
print("🔍 LOADING DICOM SERIES...")
folder = r"D:\VietRAD\rsna-intracranial-aneurysm-detection\series\1.2.826.0.1.3680043.8.498.10004684224894397679901841656954650085"

slices = [pydicom.dcmread(os.path.join(folder, f)) for f in os.listdir(folder)]
slices = [s for s in slices if hasattr(s, 'ImagePositionPatient')]
slices.sort(key=lambda x: float(x.ImagePositionPatient[2]))

dicom_arrays = [s.pixel_array.astype(np.float32) for s in slices]
z_positions = [float(s.ImagePositionPatient[2]) for s in slices]

thickness = float(slices[0].SliceThickness)
pixel_spacing = list(map(float, slices[0].PixelSpacing))
patient_id = slices[0].PatientID

num_slices = len(dicom_arrays)

print(f"✅ LOADED: {num_slices} slices")
print(f"📏 Shape: {dicom_arrays[0].shape}")

# ========================================
# DICOM WINDOWING → PNG BASE64
# ========================================
def dicom_to_png_base64(img_array, window_center=40, window_width=400):
    """Convert DICOM → PNG Base64 - NO AXES NEEDED"""
    window_low = window_center - window_width // 2
    window_high = window_center + window_width // 2
    img_clipped = np.clip(img_array, window_low, window_high)
    img_normalized = (img_clipped - window_low) / (window_high - window_low)
    img_8bit = (img_normalized * 255).astype(np.uint8)
    
    pil_img = Image.fromarray(img_8bit, mode='L')
    buffer = BytesIO()
    pil_img.save(buffer, format='PNG')
    img_str = base64.b64encode(buffer.getvalue()).decode()
    
    return f"data:image/png;base64,{img_str}"

# ========================================
# DASH APP
# ========================================
app = dash.Dash(__name__)

app.layout = html.Div([
    # BACK BUTTON
    html.A(
        html.Button("⬅ Back to Selector", 
                   style={
                       'backgroundColor': '#ff4444',
                       'color': 'white',
                       'fontSize': '16px',
                       'padding': '10px 20px',
                       'border': 'none',
                       'borderRadius': '5px',
                       'cursor': 'pointer',
                       'position': 'absolute',
                       'top': '10px',
                       'left': '10px'
                   }),
        href='http://127.0.0.1:8050'
    ),
    # HEADER
    html.Div([
        html.H1("🩻 DICOM VIEWER - DASH (NO AXES)", 
                style={'textAlign': 'center', 'color': 'white'}),
        html.P(f"Patient: {patient_id} | {num_slices} Slices", 
               style={'textAlign': 'center', 'color': 'lightgray'})
    ], style={'backgroundColor': 'black', 'padding': '15px'}),
    
    # TABS
    dcc.Tabs([
        dcc.Tab(label='👀 PREVIEW', children=[
            html.Div(className='preview-grid', children=[
                html.Div([
                    html.Img(id='preview1', className='preview-img'),
                    html.P(id='preview1-label', style={'color': 'white', 'textAlign': 'center'})
                ], className='preview-item'),
                html.Div([
                    html.Img(id='preview2', className='preview-img'),
                    html.P(id='preview2-label', style={'color': 'white', 'textAlign': 'center'})
                ], className='preview-item'),
                html.Div([
                    html.Img(id='preview3', className='preview-img'),
                    html.P(id='preview3-label', style={'color': 'white', 'textAlign': 'center'})
                ], className='preview-item')
            ])
        ]),
        
        dcc.Tab(label='🎯 INTERACTIVE', children=[
            html.Div(className='controls', children=[
                html.Div([
                    html.Label(f"🎯 Slice (0-{num_slices-1}):", 
                             style={'color': 'white', 'fontSize': 16}),
                    dcc.Slider(
                        id='slice-slider',
                        min=0, max=num_slices-1,
                        value=num_slices//2,
                        marks={i: str(i) for i in range(0, num_slices, 10)},
                        step=1
                    )
                ]),
                html.Div([
                    html.Label("🖥️ Window Width:", style={'color': 'white', 'fontSize': 16}),
                    dcc.Slider(
                        id='window-slider',
                        min=100, max=2000, value=400,
                        marks={100: 'Lung', 400: 'Brain', 800: 'Bone', 2000: 'Full'},
                        step=50
                    )
                ])
            ]),
            
            html.Div(className='main-content', children=[
                html.Div([
                    html.Img(id='main-image', className='main-img'),
                    html.Div(id='image-title', className='image-title')
                ], className='image-container'),
                
                html.Div(id='info-panel', className='info-panel')
            ])
        ]),
        
        dcc.Tab(label='📋 METADATA', children=[
            html.Div(id='metadata-content', className='metadata-content')
        ])
    ], style={'backgroundColor': 'black'})
], style={'backgroundColor': 'black', 'padding': '20px'})

# ========================================
# CSS - INLINE
# ========================================
app.index_string = '''
<!DOCTYPE html>
<html>
<head>
    {%metas%}
    <title>DICOM Viewer - DASH</title>
    {%favicon%}
    {%css%}
    <style>
        body { background: black !important; color: white !important; font-family: monospace; }
        .preview-grid { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 20px; padding: 20px; }
        .preview-item { text-align: center; }
        .preview-img { width: 100%; max-width: 300px; height: auto; border: 2px solid #333; }
        .controls { padding: 20px; background: #1a1a1a; margin: 10px; border-radius: 5px; }
        .main-content { display: flex; gap: 20px; padding: 20px; }
        .image-container { flex: 2; text-align: center; }
        .main-img { width: 100%; max-width: 800px; height: auto; border: 2px solid #00ff88; }
        .image-title { color: white; font-size: 18px; margin: 10px 0; }
        .info-panel { 
            flex: 1; background: #1a1a1a; padding: 15px; 
            border-left: 3px solid #00ff88; font-family: monospace;
            white-space: pre-line; font-size: 12px; line-height: 1.4;
        }
        .metadata-content { 
            background: #1a1a1a; padding: 20px; margin: 10px; 
            border-radius: 5px; white-space: pre-line; font-size: 14px;
        }
        .slider { width: 80% !important; margin: 10px auto !important; }
        button:hover { opacity: 0.8; }
    </style>
</head>
<body>{%app_entry%}<footer>{%config%}{%scripts%}{%renderer%}</footer></body>
</html>
'''

# ========================================
# CALLBACKS
# ========================================
@app.callback(
    [Output('preview1', 'src'), Output('preview1-label', 'children'),
     Output('preview2', 'src'), Output('preview2-label', 'children'),
     Output('preview3', 'src'), Output('preview3-label', 'children')],
    [Input('preview1', 'id')]
)
def update_preview(id):
    indices = [num_slices//4, num_slices//2, 3*num_slices//4]
    
    srcs = []
    labels = []
    
    for idx in indices:
        img_src = dicom_to_png_base64(dicom_arrays[idx], 40, 400)
        label = f"Slice {idx} | Z={z_positions[idx]:.1f}mm"
        srcs.append(img_src)
        labels.append(label)
    
    return srcs[0], labels[0], srcs[1], labels[1], srcs[2], labels[2]

@app.callback(
    [Output('main-image', 'src'), Output('image-title', 'children'), Output('info-panel', 'children')],
    [Input('slice-slider', 'value'), Input('window-slider', 'value')]
)
def update_interactive(slice_idx, window_width):
    img_src = dicom_to_png_base64(dicom_arrays[slice_idx], 40, window_width)
    title = f"🩻 SLICE {slice_idx} | Z={z_positions[slice_idx]:.1f}mm | W={window_width}"
    hu_min, hu_max = np.min(dicom_arrays[slice_idx]), np.max(dicom_arrays[slice_idx])
    hu_mean = int(np.mean(dicom_arrays[slice_idx]))
    
    info = f"""PATIENT INFO
━━━━━━━━━━━━
ID: {patient_id}
Slices: {num_slices}

CURRENT SLICE
━━━━━━━━━━━━
Slice: {slice_idx}
Z: {z_positions[slice_idx]:.1f}mm
Window: {window_width}

HU VALUES
━━━━━━━━━━━━
Min: {int(hu_min)}
Max: {int(hu_max)}
Mean: {hu_mean}

SPACING
━━━━━━━━━━━━
XY: {pixel_spacing[0]:.2f}mm
Z: {thickness:.1f}mm"""
    
    print(f"📍 Slice {slice_idx} | Z={z_positions[slice_idx]:.1f}mm | HU[{int(hu_min)},{int(hu_max)}] | W={window_width}")
    
    return img_src, title, info

@app.callback(Output('metadata-content', 'children'), [Input('metadata-content', 'id')])
def update_metadata(id):
    meta_text = f"""PATIENT INFORMATION
━━━━━━━━━━━━━━━━━━━
ID: {patient_id}
Slices: {num_slices}
Shape: {dicom_arrays[0].shape[0]}x{dicom_arrays[0].shape[1]}

SPACING
━━━━━━━━━━━━━━━━━━━
XY: {pixel_spacing[0]:.2f}mm x {pixel_spacing[1]:.2f}mm
Z: {thickness:.1f}mm

Z-RANGE
━━━━━━━━━━━━━━━━━━━
Start: {z_positions[0]:.1f}mm
End: {z_positions[-1]:.1f}mm
Total: {(z_positions[-1]-z_positions[0]):.1f}mm"""
    
    return meta_text

# ========================================
# RUN
# ========================================
if __name__ == '__main__':
    print("\n🚀 DASH DICOM VIEWER READY - NO AXES 100%!")
    print("📱 http://127.0.0.1:8051")
    print("🎯 TAB 1: PREVIEW | TAB 2: INTERACTIVE PNG | TAB 3: METADATA")
    app.run(debug=False, host='127.0.0.1', port=8051)