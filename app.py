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

# Reduce vertical whitespace
st.markdown("""
    <style>
        .block-container {
            padding-top: 1rem;
            padding-bottom: 0rem;
            padding-left: 5rem;
            padding-right: 5rem;
        }
        h1 {
            padding-top: 0rem;
        }
    </style>
""", unsafe_allow_html=True)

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
if 'ri_markers' not in st.session_state:
    st.session_state['ri_markers'] = {} 
if 'std_loader' not in st.session_state:
    st.session_state['std_loader'] = None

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
    
    # Create main layout columns
    col_main, col_analysis = st.columns([8, 2])
    
    with col_main:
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
        
    
        # RI Markers
        if st.session_state['ri_markers']:
            for name, rt_val in st.session_state['ri_markers'].items():
                # Dashed line
                fig_tic.add_vline(
                    x=rt_val, 
                    line_width=1, 
                    line_dash="dash", 
                    line_color="gold"
                )
                # Label
                fig_tic.add_annotation(
                    x=rt_val,
                    y=1.05,
                    yref="paper",
                    text=name,
                    showarrow=False,
                    font=dict(size=10, color="goldenrod")
                )
        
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
            height=250,
            bargap=0,
            barmode='overlay', # Overlay bars
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_ms, use_container_width=True)

    with col_analysis:
        st.markdown("### Pipeline")
        
        with st.expander("Pre-processing"):
            st.write("Placeholder")
            
        with st.expander("Identification"):
            st.write("Placeholder")
            
        with st.expander("Deconvolution"):
            st.write("Placeholder")

        with st.expander("Alignment"):
            st.write("Placeholder")

        with st.expander("Quantification"):
            st.write("Placeholder")

        with st.expander("Batch analysis"):
            st.write("Placeholder")

else:
    st.info("Please upload a CDF file to begin.")
