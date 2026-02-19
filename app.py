import streamlit as st
import numpy as np
import plotly.graph_objects as go
import tempfile
import os
import uuid 
from gcms_loader import GCMSLoader
from ri_analyzer import AlkaneStandardAnalyzer, calculate_retention_index

# Page configuration
st.set_page_config(page_title="GC-MS Viewer", layout="wide")


# --- THEME DEFINITIONS ---
THEMES = {
    "Nordic Night": {
        "bg_color": "#2E3440",
        "secondary_bg_color": "#3B4252",
        "text_color": "#ECEFF4",
        "accent_color": "#88C0D0",
        "grid_color": "#4C566A",
        "plot_bg": "#2E3440",
        "paper_bg": "#2E3440",
        "primary_line": "#88C0D0",
        "secondary_line": "#BF616A",
        "marker_line": "#E5E9F0"
    },
    "Clinical Clean": {
        "bg_color": "#FFFFFF",
        "secondary_bg_color": "#F0F2F6",
        "text_color": "#31333F",
        "accent_color": "#00BCD4", # Teal
        "grid_color": "#E0E0E0",
        "plot_bg": "#FFFFFF",
        "paper_bg": "#FFFFFF",
        "primary_line": "#0097A7",
        "secondary_line": "#FF5722",
        "marker_line": "#333333"
    },
    "Obsidian Pro": {
        "bg_color": "#0E1117",
        "secondary_bg_color": "#161B22",
        "text_color": "#C9D1D9",
        "accent_color": "#D29922", # Gold
        "grid_color": "#30363D",
        "plot_bg": "#0E1117",
        "paper_bg": "#0E1117",
        "primary_line": "#D29922",
        "secondary_line": "#58A6FF",
        "marker_line": "#F0F6FC"
    },
     "Solar Light": {
        "bg_color": "#FDF6E3", 
        "secondary_bg_color": "#EEE8D5", 
        "text_color": "#657B83", 
        "accent_color": "#B58900", 
        "grid_color": "#93A1A1", 
        "plot_bg": "#FDF6E3",
        "paper_bg": "#FDF6E3",
        "primary_line": "#CB4B16", 
        "secondary_line": "#268BD2", 
        "marker_line": "#586E75" 
    }
}

if 'selected_theme' not in st.session_state:
    st.session_state['selected_theme'] = "Nordic Night"

# Sidebar Theme Selector
with st.sidebar:
    st.session_state['selected_theme'] = st.selectbox(
        "Select Theme", 
        list(THEMES.keys()), 
        index=list(THEMES.keys()).index(st.session_state['selected_theme'])
    )

theme = THEMES[st.session_state['selected_theme']]

# Reduce vertical whitespace & Inject Theme CSS
st.markdown(f"""
    <style>
        .stApp {{
            background-color: {theme['bg_color']};
            color: {theme['text_color']};
        }}
        .block-container {{
            padding-top: 1rem;
            padding-bottom: 0rem;
            padding-left: 5rem;
            padding-right: 5rem;
        }}
        h1, h2, h3, h4, h5, h6, label, p {{
            color: {theme['text_color']} !important;
        }}
        /* Sidebar background */
        section[data-testid="stSidebar"] {{
            background-color: {theme['secondary_bg_color']};
        }}

        /* Compact Sidebar Styling */
        section[data-testid="stSidebar"] .block-container {{
            padding-top: 1rem;
            padding-bottom: 0rem;
        }}
        
        /* Reduce Widget Spacing in Sidebar */
        section[data-testid="stSidebar"] .stElementContainer {{
            margin-bottom: -0.5rem; 
        }}

        /* Tooltip Icon Styling */
        [data-testid="stTooltipIcon"] {{
            color: {theme['accent_color']} !important;
        }}
        [data-testid="stTooltipIcon"] svg {{
           fill: {theme['accent_color']} !important;
        }}

        /* Tooltip Content Styling - Force high contrast with darker background */
        div[data-baseweb="tooltip"], div[role="tooltip"], div[data-baseweb="popover"] {{
            background-color: {theme['bg_color']} !important;
            color: {theme['text_color']} !important;
            border: 1px solid {theme['accent_color']} !important;
            border-radius: 5px;
            opacity: 1 !important;
        }}
        
        /* Force inner content to match */
        div[data-baseweb="tooltip"] > div, div[data-baseweb="popover"] > div {{
            background-color: {theme['bg_color']} !important;
            color: {theme['text_color']} !important;
        }}


        
         /* Inputs */
        .stTextInput, .stNumberInput, .stSelectbox, .stSlider {{
            color: {theme['text_color']};
        }}
        .stSelectbox > div > div {{
             background-color: {theme['bg_color']};
             color: {theme['text_color']};
        }}
        
        /* File Uploader Styling */
        [data-testid='stFileUploader'] {{
            background-color: {theme['bg_color']};
            border-radius: 5px;
            padding: 10px;
            border: 1px dashed {theme['grid_color']};
        }}
        [data-testid='stFileUploader'] section {{
            background-color: {theme['bg_color']}; 
        }}
        [data-testid='stFileUploader'] small {{
            color: {theme['text_color']} !important; 
        }}
        [data-testid='stFileUploader'] span {{
             color: {theme['text_color']} !important; 
        }}
        /* Upload Button */
        [data-testid='stFileUploader'] button {{
             color: {theme['text_color']} !important;
             border-color: {theme['accent_color']} !important;
        }}
        
        /* Further compress file uploader container in sidebar */
        [data-testid='stFileUploader'] {{
            margin-bottom: -1rem;
        }}
        
        /* Custom CSS for Refresh Button */
        div.stButton > button:first-child {{
            font-weight: bold;
            width: 100%;
            border-radius: 5px;
            border: 2px solid {theme['accent_color']};
            background-color: transparent; 
            color: {theme['text_color']};
        }}
        div.stButton > button:first-child:hover {{
            background-color: {theme['accent_color']};
            color: {theme['bg_color']};
            border-color: {theme['accent_color']};
        }}
        
        /* Hide Streamlit Header Decoration and Footer */
        header {{background: transparent !important;}}
        div[data-testid="stDecoration"] {{visibility: hidden;}}
        #MainMenu {{visibility: hidden;}}
        footer {{visibility: hidden;}}
        
        /* Compact Sidebar Styling */
        section[data-testid="stSidebar"] .block-container {{
            padding-top: 2rem !important; /* Space for toggle */
            padding-bottom: 0rem !important;
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }}

        /* Reduce Widget Spacing */
        .stElementContainer {{
            margin-bottom: -0.2rem !important;
        }}
        
        /* Styled File Uploader Button (Match Refresh Button) */
        [data-testid='stFileUploader'] button {{
             font-size: 0.9rem !important;
             font-weight: bold !important;
             background-color: transparent !important;
             border: 2px solid {theme['accent_color']} !important;
             color: {theme['text_color']} !important;
             border-radius: 5px;
             padding: 0.2rem 0.5rem !important;
             line-height: 1.2 !important;
             min-height: 0px !important;
        }}
        [data-testid='stFileUploader'] button:hover {{
             background-color: {theme['accent_color']} !important;
             color: {theme['bg_color']} !important;
             border-color: {theme['accent_color']} !important;
        }}
        
        /* Compact File Uploader Dropzone */
        [data-testid='stFileUploader'] section {{
            padding: 1rem 0.5rem !important; /* Reduce vertical padding */
            min-height: 0px !important;
        }}
        [data-testid='stFileUploader'] {{
            margin-bottom: -1rem !important;
        }}
        
        /* Theme Selector & Dropdown Styling */
        .stSelectbox label {{
            font-size: 0.9rem !important;
            margin-bottom: 0px !important;
        }}
        /* Fix Dropdown Menu Colors (Portal/Popover) */
        div[data-baseweb="popover"], div[data-baseweb="menu"], li {{
            background-color: {theme['secondary_bg_color']} !important;
            color: {theme['text_color']} !important;
        }}

        /* Highlight selection in dropdown */
        li[aria-selected="true"] {{
             background-color: {theme['accent_color']} !important;
             color: {theme['secondary_bg_color']} !important;
        }}
        
        hr {{
            border-color: {theme['grid_color']};
        }}
        
        /* Expander Styling - Improved for Dark Themes */
        .streamlit-expanderHeader, div[data-testid="stExpander"] details > summary {{
            background-color: {theme['secondary_bg_color']} !important;
            color: {theme['text_color']} !important;
            border-radius: 5px;
            border: 1px solid {theme['grid_color']};
        }}
        
        /* Hover Effect */
        .streamlit-expanderHeader:hover, div[data-testid="stExpander"] details > summary:hover {{
             color: {theme['accent_color']} !important;
        }}

        /* Expander Content */
        .streamlit-expanderContent, div[data-testid="stExpander"] details > div[data-testid="stExpanderContent"] {{
            background-color: {theme['secondary_bg_color']} !important;
            border-radius: 0 0 5px 5px;
            border: 1px solid {theme['grid_color']};
            border-top: none;
        }}

    </style>
""", unsafe_allow_html=True)


st.title("BridgeMS alpha version 0.0.1")

# Session state initialization
if 'loader' not in st.session_state:
    st.session_state['loader'] = None
if 'loader_compare' not in st.session_state:
    st.session_state['loader_compare'] = None
if 'file_name' not in st.session_state:
    st.session_state['file_name'] = None
if 'file_name_compare' not in st.session_state:
    st.session_state['file_name_compare'] = None
if 'selected_scan_idx' not in st.session_state:
    st.session_state['selected_scan_idx'] = 0
if 'zoom_uid' not in st.session_state:
    st.session_state['zoom_uid'] = str(uuid.uuid4())
if 'ri_markers' not in st.session_state:
    st.session_state['ri_markers'] = {} 
if 'std_loader' not in st.session_state:
    st.session_state['std_loader'] = None

# Pre-processing defaults
if 'pp_compression' not in st.session_state:
    st.session_state['pp_compression'] = 15000
if 'pp_cutoff_start' not in st.session_state:
    st.session_state['pp_cutoff_start'] = 0.0
if 'pp_cutoff_end' not in st.session_state:
    st.session_state['pp_cutoff_end'] = 60.0  # Default fallback
if 'pp_noise_window' not in st.session_state:
    st.session_state['pp_noise_window'] = 15
if 'pp_bleed_peak_size' not in st.session_state:
    st.session_state['pp_bleed_peak_size'] = 31
if 'pp_spectral_cleaning' not in st.session_state:
    st.session_state['pp_spectral_cleaning'] = 1.0
if 'pp_remove_contaminants' not in st.session_state:
    st.session_state['pp_remove_contaminants'] = True # Default On

# Identification defaults
if 'id_column' not in st.session_state:
    st.session_state['id_column'] = "DB5-like"
if 'id_ri_penalty' not in st.session_state:
    st.session_state['id_ri_penalty'] = "standard"
if 'id_use_bayesian' not in st.session_state:
    st.session_state['id_use_bayesian'] = True
if 'id_kingdom' not in st.session_state:
    st.session_state['id_kingdom'] = "plant"

def run_pipeline(loader_key=None):
    """
    Applies the full processing pipeline to the specified loader (or both if None).
    """
    loaders_to_process = []
    if loader_key == 'loader' and st.session_state['loader']:
        loaders_to_process.append(st.session_state['loader'])
    elif loader_key == 'loader_compare' and st.session_state['loader_compare']:
        loaders_to_process.append(st.session_state['loader_compare'])
    else:
        if st.session_state['loader']: loaders_to_process.append(st.session_state['loader'])
        if st.session_state['loader_compare']: loaders_to_process.append(st.session_state['loader_compare'])
        
    for l in loaders_to_process:
        if st.session_state['pp_compression'] > 0:
             l.compress(
                 st.session_state['pp_compression'],
                 min_rt=st.session_state['pp_cutoff_start'] * 60.0,
                 max_rt=st.session_state['pp_cutoff_end'] * 60.0
             )
             
        if st.session_state['pp_remove_contaminants']:
             l.apply_common_contaminants_removal()

        if st.session_state['pp_noise_window'] > 0:
             l.apply_noise_reduction(st.session_state['pp_noise_window'])
             
        if st.session_state['pp_bleed_peak_size'] > 0:
             l.apply_column_bleed_correction(st.session_state['pp_bleed_peak_size'])
             
        if st.session_state['pp_spectral_cleaning'] > 0:
             l.apply_spectral_cleaning(st.session_state['pp_spectral_cleaning'])



def find_major_peaks(mz, intensity, threshold=1.0, distance=10.0):
    """
    Identifies top peaks in groupings.
    Returns:
    - peak_mz: List of m/z values for labeling
    - peak_int: List of relative intensity values for labeling location
    - peak_labels: List of label strings (e.g. "70")
    """
    peak_mz = []
    peak_int = []
    peak_labels = []
    
    # 1. Filter by threshold
    mask = intensity > threshold
    if not np.any(mask):
        return peak_mz, peak_int, peak_labels

    # Get indices of candidate peaks and their values
    candidate_indices = np.where(mask)[0]
    candidate_mz = mz[candidate_indices]
    candidate_int = intensity[candidate_indices]
    
    # Sort candidates by intensity (descending)
    sorted_order = np.argsort(candidate_int)[::-1]
    sorted_indices = candidate_indices[sorted_order]
    
    taken_mask = np.zeros(len(mz), dtype=bool)
    
    for idx in sorted_indices:
        if taken_mask[idx]:
            continue
            
        current_mz = mz[idx]
        current_int = intensity[idx]
        
        # Add to results
        peak_mz.append(current_mz)
        peak_int.append(current_int)
        peak_labels.append(f"{current_mz:.0f}") 
        
        # Mark neighbors as taken
        neighbor_mask = (np.abs(mz - current_mz) < distance)
        taken_mask[neighbor_mask] = True
        
    return peak_mz, peak_int, peak_labels

def load_cdf_file(uploaded_file):
    """Helper to save and load a CDF file."""
    if uploaded_file is None:
        return None
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=".cdf") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_file_path = tmp_file.name
    
    try:
        loader = GCMSLoader(tmp_file_path)
        loader.load()
        return loader
    except Exception as e:
        st.error(f"Error loading file {uploaded_file.name}: {e}")
        return None

# Sidebar for file upload
with st.sidebar:
    st.header("Upload Data")
    uploaded_file = st.file_uploader("Primary File (CDF)", type=["cdf", "CDF"], key="primary_uploader")
    
    st.divider()
    
    uploaded_file_compare = st.file_uploader("Compare File (Optional)", type=["cdf", "CDF"], key="compare_uploader")

    st.divider()
    
    uploaded_std = st.file_uploader("Standard Sample (Alkane)", type=["cdf", "CDF"], key="std_uploader")

    # Load Standard File
    if uploaded_std is not None:
        if 'std_filename' not in st.session_state or st.session_state['std_filename'] != uploaded_std.name:
            std_loader = load_cdf_file(uploaded_std)
            if std_loader:
                st.session_state['std_loader'] = std_loader
                st.session_state['std_filename'] = uploaded_std.name
                
                # Analyze!
                with st.spinner("Analyzing Alkane Standard..."):
                    analyzer = AlkaneStandardAnalyzer("MassSpec libraries/alkanes.MSP")
                    markers = analyzer.identify_alkanes(std_loader)
                    st.session_state['ri_markers'] = markers
                    if markers:
                        st.success(f"Identified {len(markers)} standards: {', '.join(markers.keys())}")
                    else:
                        st.warning("No alkane standards identified.")


                        
    # Load Primary File
    if uploaded_file is not None:
        if st.session_state['file_name'] != uploaded_file.name:
            loader = load_cdf_file(uploaded_file)
            if loader:
                st.session_state['loader'] = loader
                st.session_state['file_name'] = uploaded_file.name
                st.session_state['selected_scan_idx'] = 0 
                st.session_state['zoom_uid'] = str(uuid.uuid4()) # Reset zoom on new file 
                
                # Update cutoff end to max RT
                try:
                    rt, _ = loader.get_tic()
                    # Reset cutoffs to full range by default
                    min_rt = np.min(rt) / 60.0 # Convert to minutes
                    max_rt = np.max(rt) / 60.0 # Convert to minutes
                    
                    st.session_state['pp_cutoff_start'] = float(min_rt)
                    st.session_state['pp_cutoff_end'] = float(max_rt)
                except Exception as e:
                    st.error(f"Error calculating max RT: {e}") 
                    
                # Apply Compression & Cutoffs
                if st.session_state['pp_compression'] > 0:
                     with st.spinner("Processing (Compression + Cutoffs)..."):
                        # Run pipeline
                        run_pipeline('loader')



    # Load Compare File
    if uploaded_file_compare is not None:
        if st.session_state['file_name_compare'] != uploaded_file_compare.name:
            loader_compare = load_cdf_file(uploaded_file_compare)
            if loader_compare:
                st.session_state['loader_compare'] = loader_compare
                st.session_state['file_name_compare'] = uploaded_file_compare.name
                
                # Apply Compression to Compare File too
                # Use same target and cutoffs
                if st.session_state['pp_compression'] > 0:
                     # Run pipeline
                     run_pipeline('loader_compare')

    else:
        # Clear comparison if removed
        if st.session_state['loader_compare'] is not None:
            st.session_state['loader_compare'] = None
            st.session_state['file_name_compare'] = None

# Main Layout
col_main, col_analysis = st.columns([8, 2])

with col_analysis:
    # Pipeline Header with Refresh Button
    # Use Equal columns to give button plenty of space
    c_pipe, c_refresh = st.columns([2, 3])
    with c_pipe:
        st.markdown("### Pipeline")
    with c_refresh:
        # Use use_container_width=True to make it wider (fill column)
        if st.button("Refresh", key="refresh_pipeline", use_container_width=True):
            with st.spinner("Refreshing..."):
                 run_pipeline()
            st.rerun()
    
    with st.expander("Pre-processing"):
        st.session_state['pp_compression'] = st.number_input(
            "Compression (target N scans)", 
            min_value=1, 
            value=st.session_state['pp_compression'],
            step=1,
            on_change=run_pipeline,
            help="Reduces file size by binning scans (per ion) to a target number. Preserves peak integrity."
        )
        
        c1, c2 = st.columns(2)
        with c1:
            st.session_state['pp_cutoff_start'] = st.number_input(
                "Cutoff start (min)", 
                min_value=0.0, 
                value=st.session_state['pp_cutoff_start'],
                step=0.1,
                on_change=run_pipeline,
                help="Excludes beginning of chromatogram (e.g. solvent delay)."
            )
        with c2:
            st.session_state['pp_cutoff_end'] = st.number_input(
                "Cutoff end (min)", 
                min_value=0.0, 
                value=st.session_state['pp_cutoff_end'],
                step=0.1,
                on_change=run_pipeline,
                help="Excludes end of chromatogram."
            )
            
        st.session_state['pp_noise_window'] = st.number_input(
            "Electric noise reduction (window size in scans)", 
            min_value=1, 
            value=st.session_state['pp_noise_window'],
            step=1,
            on_change=run_pipeline,
            help="Smoothes high-frequency noise using Savitzky-Golay. Larger windows smooth more but may distort peak shapes."
        )
        
        st.session_state['pp_remove_contaminants'] = st.checkbox(
            "Remove common contaminants",
            value=st.session_state['pp_remove_contaminants'],
            on_change=run_pipeline,
            help="Removes specific ions (18, 28, 32, 40, 44)."
        )
        
        st.session_state['pp_bleed_peak_size'] = st.number_input(
            "Column bleed (peak size in scans)", 
            min_value=1, 
            value=st.session_state['pp_bleed_peak_size'],
            step=1,
            on_change=run_pipeline,
            help="Corrects baseline drift by subtracting local minimums. Window size ≈ peak width."
        )
        
        st.session_state['pp_spectral_cleaning'] = st.number_input(
            "Spectral cleaning cutoff (%)", 
            min_value=0.0, 
            max_value=100.0,
            value=st.session_state['pp_spectral_cleaning'],
            step=0.1,
            format="%.2f",
            on_change=run_pipeline,
            help="Removes ions with intensity below this % threshold in each scan."
        )

        
    with st.expander("Identification"):
        st.session_state['id_column'] = st.selectbox(
            "Column",
            ["DB1-like", "DB5-like", "DB-WAX-like"],
            index=["DB1-like", "DB5-like", "DB-WAX-like"].index(st.session_state['id_column']),
            help="Select the column type used for analysis. Used for RI calculation."
        )

        st.session_state['id_ri_penalty'] = st.selectbox(
            "RI Penalty",
            ["none", "light", "standard", "heavy"],
            index=["none", "light", "standard", "heavy"].index(st.session_state['id_ri_penalty']),
            help="Penalize matches with larger retention index deviations."
        )

        st.session_state['id_use_bayesian'] = st.checkbox(
            "Use Bayesian scoring",
            value=st.session_state['id_use_bayesian'],
            help="Enable Bayesian scoring to improve identification accuracy."
        )

        if st.session_state['id_use_bayesian']:
            st.session_state['id_kingdom'] = st.selectbox(
                "Kingdom",
                ["plant", "animal", "fungi", "bacteria/archaea"],
                index=["plant", "animal", "fungi", "bacteria/archaea"].index(st.session_state['id_kingdom']),
                help="Select the biological kingdom to refine Bayesian priors."
            )
        
    with st.expander("Deconvolution"):
        st.write("Placeholder")

    with st.expander("Batch analysis"):
        st.write("Placeholder")

with col_main:
    if st.session_state['loader']:
        loader = st.session_state['loader']
        loader_compare = st.session_state['loader_compare']
        
        # Extract TIC (Primary)
        rt, tic = loader.get_tic()
        rt = rt / 60.0 # Convert to minutes
        
        # Display directly (Loader now handles compression)
        if len(rt) == 0:
            st.warning("No data available. Adjust cutoffs or reload file.")
            # Stop further processing to avoid errors
            st.stop()
            
        rt_display = rt
        tic_display = tic
        
        # Ensure selected_scan_idx is within bounds
        if st.session_state['selected_scan_idx'] >= len(rt):
             st.session_state['selected_scan_idx'] = len(rt) - 1
        if st.session_state['selected_scan_idx'] < 0:
             st.session_state['selected_scan_idx'] = 0
        
        # --- Upper Section: TIC ---
        title_text = f"TIC - {st.session_state['file_name']}"
        if st.session_state['file_name_compare']:
            title_text += f" vs {st.session_state['file_name_compare']}"
            
        st.subheader(title_text)
        
        st.markdown("**Click on a point in the chart below to select a scan.**")
    

        # Create interactive TIC plot
        fig_tic = go.Figure()
        
        # Primary Trace
        # Use Scattergl for better performance with large datasets (e.g. 15k points)
        fig_tic.add_trace(go.Scattergl(
            x=rt_display, 
            y=tic_display, 
            mode='lines+markers', 
            name=st.session_state['file_name'], 
            marker=dict(size=6, opacity=0), 
            line=dict(color=theme['primary_line'], width=1),
            hoverinfo='x+y',
            uid="primary_tic" # Helps Plotly preserve state (zoom) across reruns
        ))
        
        # Secondary Trace (Overlay)
        if loader_compare:
            rt_c, tic_c = loader_compare.get_tic()
            rt_c = rt_c / 60.0
            
            # Display directly
            rt_c_display = rt_c
            tic_c_display = tic_c
            
            fig_tic.add_trace(go.Scattergl(
                x=rt_c_display, 
                y=tic_c_display, 
                mode='lines', # No markers needed for secondary unless we want to click on it too
                name=st.session_state['file_name_compare'], 
                line=dict(color=theme['secondary_line'], width=1),
                hoverinfo='x+y',
                uid="compare_tic"
            ))
        
    
        # RI Markers
        if st.session_state['ri_markers']:
            for name, rt_val in st.session_state['ri_markers'].items():
                # Dashed line
                fig_tic.add_vline(
                    x=rt_val, 
                    line_width=1, 
                    line_dash="dash", 
                    line_color=theme['marker_line']
                )
                # Label
                fig_tic.add_annotation(
                    x=rt_val,
                    y=1.05,
                    yref="paper",
                    text=name,
                    showarrow=False,
                    font=dict(size=10, color=theme['accent_color'])
                )
        
        # Highlight selected time on TIC
        selected_scan = st.session_state['selected_scan_idx']
        selected_rt = rt[selected_scan] 
        
        # Set layout for interactivity
        fig_tic.update_layout(
            paper_bgcolor=theme['paper_bg'],
            plot_bgcolor=theme['plot_bg'],
            font=dict(color=theme['text_color']),
            xaxis=dict(
                title="Retention Time (min)", 
                showspikes=True, 
                spikemode='across', 
                spikesnap='cursor', 
                spikedash='dash',
                spikecolor=theme['accent_color'],
                spikethickness=1,
                gridcolor=theme['grid_color'],
                zerolinecolor=theme['grid_color'],
                uirevision=True # Keep zoom
            ),
            yaxis=dict(
                title="Total Intensity (Avg)", 
                gridcolor=theme['grid_color'],
                zerolinecolor=theme['grid_color'],
                uirevision=True
            ),
            margin=dict(l=0, r=0, t=30, b=0),
            height=250,
            hovermode="x", 
            clickmode='event', 
            dragmode='zoom',
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            uirevision=True, # Preserves zoom on rerun
        )
        
        # Use on_select="rerun" to capture click events
        event = st.plotly_chart(
            fig_tic, 
            use_container_width=True, 
            on_select="rerun", 
            selection_mode="points", 
            key="tic_chart",
            config={'scrollZoom': True, 'displayModeBar': True}
        )
        
        # Handle Selection Event
        if event and "selection" in event and event["selection"]["points"]:
            clicked_point = event["selection"]["points"][0]
            clicked_rt = clicked_point["x"]
            
            # Determine scan index in Primary file
            idx = (np.abs(rt - clicked_rt)).argmin()
            
            if idx != st.session_state['selected_scan_idx']:
                 st.session_state['selected_scan_idx'] = int(idx)
                 st.rerun()
    
        
        # Calculate RI for current scan
        current_rt_val = rt[st.session_state['selected_scan_idx']]
        ri_val = None
        if st.session_state['ri_markers']:
             ri_val = calculate_retention_index(current_rt_val, st.session_state['ri_markers'])
    
        # Compact Slider Layout
        col1, col2 = st.columns([2, 1])
        with col1:
            manual_idx = st.slider(
                "Select Scan Index (Primary)", 
                0, 
                len(rt)-1, 
                key="slider_scan_idx", 
                value=st.session_state['selected_scan_idx'],
                label_visibility="collapsed"
            )
        with col2:
            ri_text = f" | RI: {ri_val:.0f}" if ri_val is not None else ""
            st.caption(f"Scan: {st.session_state['selected_scan_idx']} | RT: {current_rt_val:.2f} min{ri_text}")
    
        if manual_idx != st.session_state['selected_scan_idx']:
            st.session_state['selected_scan_idx'] = manual_idx
            st.rerun()
        
        # --- Lower Section: Mass Spectrum ---
        current_scan_idx = st.session_state['selected_scan_idx']
        current_rt = rt[current_scan_idx]
        
        header_text = f"Mass Spectrum at {current_rt:.2f} min"
        if ri_val is not None:
            header_text += f"; RI = {ri_val:.0f}"
            
        st.subheader(header_text)
        
        fig_ms = go.Figure()
    
        # Function to Process and Add Trace
        def add_spectrum_trace(loader_obj, scan_idx, color, name, show_legend=True):
            try:
                mz_s, intensity_s = loader_obj.get_spectrum(scan_idx)
                
                # Filter m/z >= 39
                mask_s = mz_s >= 39.0
                mz_s = mz_s[mask_s]
                intensity_s = intensity_s[mask_s]
                
                if len(mz_s) == 0:
                    return # Empty
                    
                # Normalize
                max_int_s = np.max(intensity_s)
                rel_intensity_s = (intensity_s / max_int_s * 100) if max_int_s > 0 else intensity_s
                
                # Spectrum
                fig_ms.add_trace(go.Bar(
                    x=mz_s, 
                    y=rel_intensity_s, 
                    name=name, 
                    marker_color=color,
                    width=0.4, 
                    opacity=0.6 if loader_compare else 1.0, # Transparency if overlaying
                    hovertext=[f"m/z: {m:.1f}<br>Rel: {r:.1f}%" for m, r in zip(mz_s, rel_intensity_s)],
                    showlegend=show_legend
                ))
                
                # Labels
                p_mz, p_int, p_lbl = find_major_peaks(mz_s, rel_intensity_s, threshold=1.0, distance=10.0)
                if p_mz:
                    fig_ms.add_trace(go.Scatter(
                        x=p_mz,
                        y=p_int,
                        mode='text',
                        text=p_lbl,
                        textposition='top center',
                        textfont=dict(size=11, color=color),
                        hoverinfo='skip',
                        showlegend=False
                    ))
            except Exception as e:
                st.error(f"Error processing spectrum for {name}: {e}")
    
        # Add Primary Spectrum
        add_spectrum_trace(loader, current_scan_idx, theme['primary_line'], st.session_state['file_name'])
        
        # Add Compare Spectrum (if exists)
        if loader_compare:
            # Find closest scan in secondary file based on RT
            rt_c, _ = loader_compare.get_tic()
            rt_c = rt_c / 60.0 # Convert to minutes first!
            idx_c = (np.abs(rt_c - current_rt)).argmin()
            
            add_spectrum_trace(loader_compare, int(idx_c), theme['secondary_line'], st.session_state['file_name_compare'])
    
        fig_ms.update_layout(
            paper_bgcolor=theme['paper_bg'],
            plot_bgcolor=theme['plot_bg'],
            font=dict(color=theme['text_color']),
            xaxis=dict(
                title="m/z", 
                gridcolor=theme['grid_color'],
                zerolinecolor=theme['grid_color']
            ),
            yaxis=dict(
                title="Relative Intensity (%)", 
                range=[0, 120],
                gridcolor=theme['grid_color'],
                zerolinecolor=theme['grid_color']
            ),
            margin=dict(l=0, r=0, t=30, b=0),
            height=250,
            bargap=0,
            barmode='overlay', # Overlay bars
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        # Use on_select="ignore" for consistent behavior or just default
        st.plotly_chart(fig_ms, use_container_width=True, key="ms_chart")

    else:
        st.info("Please upload a CDF file to begin.")


