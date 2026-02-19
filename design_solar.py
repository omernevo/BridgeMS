
import streamlit as st
import numpy as np
import plotly.graph_objects as go
import tempfile
import os
from gcms_loader import GCMSLoader

# --- HARDCODED THEME: Solar Light ---
theme = {
    "bg_color": "#FDF6E3", # Solarized Base3
    "secondary_bg_color": "#EEE8D5", # Solarized Base2
    "text_color": "#657B83", # Solarized Content
    "accent_color": "#B58900", # Solarized Yellow
    "grid_color": "#93A1A1", # Solarized Base1
    "plot_bg": "#FDF6E3",
    "paper_bg": "#FDF6E3",
    "primary_line": "#CB4B16", # Solarized Orange
    "secondary_line": "#268BD2", # Solarized Blue
    "marker_line": "#586E75" # Solarized Base01
}

st.set_page_config(page_title="Solar Light", layout="wide")

st.markdown(f"""
    <style>
        .stApp {{ background-color: {theme['bg_color']}; color: {theme['text_color']}; }}
        .block-container {{ padding-top: 1rem; padding-bottom: 0rem; padding-left: 5rem; padding-right: 5rem; }}
        h1, h2, h3, h4, h5, h6, span, div, label, p {{ color: {theme['text_color']} !important; }}
        section[data-testid="stSidebar"] {{ background-color: {theme['secondary_bg_color']}; }}
        .stTextInput, .stNumberInput, .stSelectbox, .stSlider {{ color: {theme['text_color']}; }}
        hr {{ border-color: {theme['grid_color']}; }}
    </style>
""", unsafe_allow_html=True)

st.title("Solar Light Theme")

# Data Loading Logic (Simplified)
if 'loader' not in st.session_state:
    st.session_state['loader'] = None
    demo_file = "linda_nt080-b_5.CDF"
    if os.path.exists(demo_file):
        try:
            loader = GCMSLoader(demo_file)
            loader.load()
            st.session_state['loader'] = loader
            st.session_state['file_name'] = demo_file
        except: pass

if st.session_state['loader']:
    loader = st.session_state['loader']
    rt, tic = loader.get_tic()
    rt = rt / 60.0
    
    st.subheader(f"TIC - {st.session_state['file_name']}")
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=rt, y=tic, mode='lines', line=dict(color=theme['primary_line'])))
    fig.update_layout(
        paper_bgcolor=theme['paper_bg'], plot_bgcolor=theme['plot_bg'],
        font=dict(color=theme['text_color']),
        xaxis=dict(gridcolor=theme['grid_color']), yaxis=dict(gridcolor=theme['grid_color']),
        margin=dict(l=0, r=0, t=30, b=0), height=300
    )
    st.plotly_chart(fig, use_container_width=True)
