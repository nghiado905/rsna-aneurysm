import dash
from dash import dcc, html, Output, Input
import plotly.graph_objects as go
import numpy as np
from skimage import measure
import nibabel as nib
import os
from pathlib import Path
from query_metadata import AneurysmMetadata

# ========================================
# LOAD DATA TỪ .NII + METADATA
# ========================================
print("🔍 LOADING NIfTI VOLUME...")
processed_folder = r"D:\VietRAD\rsna-intracranial-aneurysm-detection\PROCESSED_NII\Basilar_Tip"
series_name = "1.2.826.0.1.3680043.8.498.31629979420404800139928339434297456334"

# INIT METADATA
meta = AneurysmMetadata(r"D:\VietRAD\rsna-intracranial-aneurysm-detection\train.csv")
info = meta.get(series_name)

# TÌM FILE .NII
nii_file = f"{series_name}.nii"
nii_path = os.path.join(processed_folder, nii_file)

if not os.path.exists(nii_path):
    print(f"❌ Không tìm thấy: {nii_path}")
    exit()

# LOAD NIfTI
print(f"✅ Loading: {nii_path}")
nii = nib.load(nii_path)
volume = nii.get_fdata()
volume_norm = (volume - np.min(volume)) / (np.max(volume) - np.min(volume) + 1e-7)

print(f"✅ Volume shape: {volume.shape}")
print(f"📏 Total slices: {volume.shape[0]}")

# 3 ISOSURFACES
print("🎨 Creating 3D surfaces...")
verts1, faces1, _, _ = measure.marching_cubes(volume_norm, 0.3)
verts2, faces2, _, _ = measure.marching_cubes(volume_norm, 0.5)
verts3, faces3, _, _ = measure.marching_cubes(volume_norm, 0.7)

print(f"   Cyan surface: {len(verts1)} vertices")
print(f"   Red surface:  {len(verts2)} vertices") 
print(f"   Yellow surface: {len(verts3)} vertices")

# PRINT METADATA
print(f"\n📋 METADATA:")
print(f"   Patient: {info['PatientAge']} tuổi, {info['PatientSex']}")
print(f"   Aneurysm: {info['Aneurysm Present']}")

# ========================================
# DASH APP
# ========================================
app = dash.Dash(__name__)

app.layout = html.Div([
    # HEADER
    html.Div([
        html.H1("🧠 3D COLORED BRAIN", 
                style={'textAlign': 'center', 'color': 'white', 'margin': '20px'}),
        html.P(f"Shape: {volume.shape} | {volume.shape[0]} slices", 
               style={'textAlign': 'center', 'color': 'lightgray'})
    ], style={'backgroundColor': 'black', 'padding': '10px'}),
    
    # TABS - THÊM METADATA TAB
    dcc.Tabs([
        # TAB 1: 3D BRAIN (GIỮ NGUYÊN)
        dcc.Tab(label='🧠 3D BRAIN', children=[
            dcc.Graph(id='3d-brain', style={'height': '700px'})
        ]),
        
        # # TAB 2: 2D SLICES (GIỮ NGUYÊN)
        # dcc.Tab(label='📸 2D SLICES', children=[
        #     dcc.Graph(id='2d-slices', style={'height': '400px'})
        # ]),
        
        # TAB 3: METADATA - MỚI!
        dcc.Tab(label='📋 METADATA', children=[
            html.Div(id='metadata')
        ])
    ], style={'backgroundColor': 'black'})
], style={'backgroundColor': 'black', 'padding': '20px'})

# ========================================
# CALLBACKS
# ========================================
@app.callback(Output('3d-brain', 'figure'), 
              [Input('3d-brain', 'id')])
def update_3d_brain(id):
    fig = go.Figure()
    
    # 3 SURFACES (GIỮ NGUYÊN 100%)
    fig.add_trace(go.Mesh3d(
        x=verts1[:,0], y=verts1[:,1], z=verts1[:,2],
        i=faces1[:,0], j=faces1[:,1], k=faces1[:,2],
        color='cyan', opacity=0.6, name='Outer Brain',
        lighting=dict(ambient=0.3, diffuse=0.8, fresnel=0.5, specular=0.5)
    ))
    
    fig.add_trace(go.Mesh3d(
        x=verts2[:,0], y=verts2[:,1], z=verts2[:,2],
        i=faces2[:,0], j=faces2[:,1], k=faces2[:,2],
        color='red', opacity=0.8, name='Brain Tissue',
        lighting=dict(ambient=0.3, diffuse=0.8, fresnel=0.5, specular=0.5)
    ))
    
    fig.add_trace(go.Mesh3d(
        x=verts3[:,0], y=verts3[:,1], z=verts3[:,2],
        i=faces3[:,0], j=faces3[:,1], k=faces3[:,2],
        color='yellow', opacity=1.0, name='Vessels/Bone',
        lighting=dict(ambient=0.3, diffuse=0.8, fresnel=0.5, specular=0.5)
    ))
    
    fig.update_layout(
        scene=dict(
            bgcolor='black',
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.2), up=dict(x=0, y=0, z=1)),
            xaxis=dict(showgrid=False, showticklabels=False),
            yaxis=dict(showgrid=False, showticklabels=False),
            zaxis=dict(showgrid=False, showticklabels=False)
        ),
        paper_bgcolor='black',
        font_color='white',
        width=1200, height=700,
        showlegend=True,
        legend=dict(
            yanchor="top", y=0.99, xanchor="left", x=0.01,
            bgcolor="rgba(0,0,0,0.8)", bordercolor="white", borderwidth=1
        )
    )
    return fig

@app.callback(Output('2d-slices', 'figure'), 
              [Input('2d-slices', 'id')])
def update_2d_slices(id):
    num_slices = volume.shape[0]
    indices = [num_slices//4, num_slices//2, 3*num_slices//4]
    
    fig = go.Figure()
    
    for i, idx in enumerate(indices):
        fig.add_trace(go.Image(
            z=volume[idx],
            colormap='gray',
            name=f'Slice {idx}'
        ))
    
    fig.update_layout(
        title="2D SLICES PREVIEW",
        width=1200, height=400,
        paper_bgcolor='black',
        font_color='white'
    )
    return fig

# CALLBACK MỚI - METADATA TAB
@app.callback(Output('metadata', 'children'), 
              [Input('metadata', 'id')])
def update_metadata(id):
    # TÍNH VỊ TRÍ ANEURYSM
    locs = [f.replace(' Artery', '').replace('Internal Carotid', 'ICA') 
            for f in meta.fields[4:-1] if info[f] == 1]
    loc_text = ', '.join(locs) if locs else 'Không có'
    
    aneurysm_status = "✅ CÓ" if info['Aneurysm Present'] else "❌ KHÔNG"
    color = 'lightgreen' if info['Aneurysm Present'] else 'lightcoral'
    
    metadata_html = html.Div([
        html.H3(f"👤 Patient: {info['PatientAge']} tuổi, {info['PatientSex']}", 
                style={'color': 'lightgreen'}),
        html.P(f"🩻 Modality: {info['Modality']}"),
        html.P(f"📏 Volume: {volume.shape} | {volume.shape[0]} slices"),
        html.H3(f"🧠 Aneurysm: {aneurysm_status}", style={'color': color}),
        html.P(f"📍 Vị trí: {loc_text}", style={'fontSize': 16}),
        html.Hr(),
        html.P(f"💾 Series: {series_name[:30]}...", style={'color': 'lightgray'})
    ], style={'color': 'white', 'padding': '20px', 'backgroundColor': '#1a1a1a'})
    
    return metadata_html

# ========================================
# RUN
# ========================================
if __name__ == '__main__':
    print("\n🚀 STARTING DASH SERVER...")
    print("📱 Open: http://127.0.0.1:8050")
    print("⏳ NIfTI + Metadata LOADED!")
    print(f"🎯 Patient: {info['PatientAge']}y | Aneurysm: {info['Aneurysm Present']}")
    app.run(debug=False, host='127.0.0.1', port=8050)