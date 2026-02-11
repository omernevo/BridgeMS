import streamlit as st
import numpy as np
import plotly.graph_objects as go
import tempfile
import os
import uuid 
from gcms_loader import GCMSLoader

# Page configuration
st.set_page_config(page_title="GC-MS Viewer", layout="wide")

st.title("GC-MS Data Analysis")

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

    # Load Primary File
    if uploaded_file is not None:
        if st.session_state['file_name'] != uploaded_file.name:
            loader = load_cdf_file(uploaded_file)
            if loader:
                st.session_state['loader'] = loader
                st.session_state['file_name'] = uploaded_file.name
                st.session_state['selected_scan_idx'] = 0 
                st.session_state['zoom_uid'] = str(uuid.uuid4()) # Reset zoom on new file 

    # Load Compare File
    if uploaded_file_compare is not None:
        if st.session_state['file_name_compare'] != uploaded_file_compare.name:
            loader_compare = load_cdf_file(uploaded_file_compare)
            if loader_compare:
                st.session_state['loader_compare'] = loader_compare
                st.session_state['file_name_compare'] = uploaded_file_compare.name
    else:
        # Clear comparison if removed
        if st.session_state['loader_compare'] is not None:
            st.session_state['loader_compare'] = None
            st.session_state['file_name_compare'] = None

# Main Layout
if st.session_state['loader']:
    loader = st.session_state['loader']
    loader_compare = st.session_state['loader_compare']
    
    # Extract TIC (Primary)
    rt, tic = loader.get_tic()
    rt = rt / 60.0 # Convert to minutes
    
    # Optimize: Downsample TIC for display (Factor of 5)
    DOWNSAMPLE_FACTOR = 5
    limit = (len(rt) // DOWNSAMPLE_FACTOR) * DOWNSAMPLE_FACTOR
    rt_display = rt[:limit].reshape(-1, DOWNSAMPLE_FACTOR).mean(axis=1)
    tic_display = tic[:limit].reshape(-1, DOWNSAMPLE_FACTOR).mean(axis=1)
    
    # --- Upper Section: TIC ---
    title_text = f"TIC - {st.session_state['file_name']}"
    if st.session_state['file_name_compare']:
        title_text += f" vs {st.session_state['file_name_compare']}"
        
    st.subheader(title_text)
    
    st.markdown("**Click on a point in the chart below to select a scan.**")

    # Create interactive TIC plot
    fig_tic = go.Figure()
    
    # Primary Trace
    fig_tic.add_trace(go.Scatter(
        x=rt_display, 
        y=tic_display, 
        mode='lines+markers', 
        name=st.session_state['file_name'], 
        marker=dict(size=6, opacity=0), 
        line=dict(color='royalblue', width=1),
        hoverinfo='x+y',
        uid="primary_tic" # Helps Plotly preserve state (zoom) across reruns
    ))
    
    # Secondary Trace (Overlay)
    if loader_compare:
        rt_c, tic_c = loader_compare.get_tic()
        rt_c = rt_c / 60.0
        limit_c = (len(rt_c) // DOWNSAMPLE_FACTOR) * DOWNSAMPLE_FACTOR
        rt_c_display = rt_c[:limit_c].reshape(-1, DOWNSAMPLE_FACTOR).mean(axis=1)
        tic_c_display = tic_c[:limit_c].reshape(-1, DOWNSAMPLE_FACTOR).mean(axis=1)
        
        fig_tic.add_trace(go.Scatter(
            x=rt_c_display, 
            y=tic_c_display, 
            mode='lines', # No markers needed for secondary unless we want to click on it too
            name=st.session_state['file_name_compare'], 
            line=dict(color='darkorange', width=1),
            hoverinfo='x+y',
            uid="compare_tic"
        ))
    
    # Highlight selected time on TIC
    selected_scan = st.session_state['selected_scan_idx']
    selected_rt = rt[selected_scan] 
    
    # Set layout for interactivity
    fig_tic.update_layout(
        xaxis=dict(
            title="Retention Time (min)", 
            showspikes=True, 
            spikemode='across', 
            spikesnap='cursor', 
            spikedash='dash',
            spikecolor='red',
            spikethickness=1,
            uirevision=True # Keep zoom
        ),
        yaxis=dict(title="Total Intensity (Avg)", uirevision=True),
        margin=dict(l=0, r=0, t=30, b=0),
        height=300,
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

    # Manual Slider (Primary)
    manual_idx = st.slider(
        "Select Scan Index (Primary)", 
        0, 
        len(rt)-1, 
        key="slider_scan_idx", 
        value=st.session_state['selected_scan_idx']
    )
    
    if manual_idx != st.session_state['selected_scan_idx']:
        st.session_state['selected_scan_idx'] = manual_idx
        st.rerun()
        
    st.caption(f"Selected Scan: {st.session_state['selected_scan_idx']} (RT: {rt[st.session_state['selected_scan_idx']]:.2f} min) [Zoom ID: {st.session_state['zoom_uid'][:8]}]")
    
    # --- Lower Section: Mass Spectrum ---
    current_scan_idx = st.session_state['selected_scan_idx']
    current_rt = rt[current_scan_idx]
    
    st.subheader(f"Mass Spectrum at {current_rt:.2f} min")
    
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
    add_spectrum_trace(loader, current_scan_idx, 'royalblue', st.session_state['file_name'])
    
    # Add Compare Spectrum (if exists)
    if loader_compare:
        # Find closest scan in secondary file based on RT
        rt_c, _ = loader_compare.get_tic()
        rt_c = rt_c / 60.0 # Convert to minutes first!
        idx_c = (np.abs(rt_c - current_rt)).argmin()
        
        add_spectrum_trace(loader_compare, int(idx_c), 'darkorange', st.session_state['file_name_compare'])

    fig_ms.update_layout(
        xaxis_title="m/z",
        yaxis_title="Relative Intensity (%)",
        yaxis_range=[0, 120], 
        margin=dict(l=0, r=0, t=30, b=0),
        height=300,
        bargap=0,
        barmode='overlay', # Overlay bars
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_ms, use_container_width=True)

else:
    st.info("Please upload a CDF file to begin.")
