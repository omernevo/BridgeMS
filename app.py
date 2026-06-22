import streamlit as st
print('--- Streamlit script rerun! ---')
st.set_page_config(page_title="GC-MS Viewer", layout="wide", initial_sidebar_state="collapsed")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import tempfile
import os
import uuid 
from src.gcms_loader import get_loader
from src.ri_analyzer import AlkaneStandardAnalyzer, calculate_retention_index
from src.deconvolution import Deconvoluter
from src.msp_parser import parse_msp
from src.identification import LibraryMatcher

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
            padding-left: 1rem;
            padding-right: 1rem;
        }}
        @media (min-width: 1200px) {{
            .block-container {{
                padding-left: 4rem;
                padding-right: 4rem;
            }}
        }}
        h1, h2, h3, h4, h5, h6, label, p {{
            color: {theme['text_color']} !important;
        }}
        /* Mobile/Small Screen Tweaks */
        @media (max-width: 800px) {{
             .block-container {{
                padding-left: 0.5rem;
                padding-right: 0.5rem;
            }}
            h1 {{ font-size: 1.5rem !important; }}
            h2 {{ font-size: 1.25rem !important; }}
            h3 {{ font-size: 1.1rem !important; }}
            .stButton button {{ font-size: 0.8rem !important; }}
        }}
        /* Sidebar background */
        section[data-testid="stSidebar"] {{
            background-color: {theme['secondary_bg_color']};
        }}
        
        button[data-testid="baseButton-secondary"]:has(p:contains("ID_VIEW_EYE")) p {{
            display: none !important;
        }}
        
        button[data-testid="baseButton-secondary"]:has(p:contains("ID_VIEW_EYE"))::before {{
            content: '';
            position: absolute;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
            width: 24px;
            height: 24px;
            background-color: {theme['text_color']} !important;
            -webkit-mask-image: url('data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACAAAAARCAYAAAC8XK78AAADMElEQVR4nJWWTU9bRxSGz1zj+iLZOF1gpCSb0FLhqIYuajZhD9sGaNJiVk26Sv9Ak0pps0hYFGfdsElNYFvS8KVGwj+hAalhAYKljb1AXArXEjNPF8bXHrBNeqSRZs7HO++Ze2bOVVqfIv9XlIgSJUo5IiKCGIHqTLD9pCW6ElEiHXXPy8VxnGBujJHjk39FEOns7KzbVNV2xqx1DkoJgnQELFUtvmpoTEApJUqUHBwcyNraqqyursnm5qaUSiVBkER3QlKpz2VkZERGR0flypWPBUEwXMhNNSaMiGh9itYabTTGmHNDA2CMYXZ2lr7P+jgLw3VdkjeTJG8mcV030Pf1fcqLF7+hdTW2OW51aKNpQ6AK4HkemUwm2CAS+YiHD39kb2+Pmuzu7vLop0dEIpHAL5OZxPMOzxJoTsIi0MypUqkwNjYWgIbDHeTmcgBUKj7r+XXevv0L3/cBmJ9/RTgcDvxv3/4K3/eDhC4hYBsBnjz5JQATESYnvwVgZ2eHdDqNiHDnztccHx8HpzE1NWXFPP75cfAZP5gAwNbWFrFYzAJbXl4C4O43dwPdgx8esF/aZ+7VHAArKytWTDQa5f37f5qS0LoNgWw2awE5jsO7d38DkEwmLX0i0U1/fz8AGxsbhEIhK3Zm5tfmBIymfrHPSTwet9bGGCkUiiIiMvjFoKXf3y/J4OCAiIgUi0XRWrfFsqRZEQIUi0WuX79mZXLv3ndBDQwNDQX6dPpLtre3Abj//X0r5uq1qxQKhZYnINq0LsJcLmeBua7Lmzd/AuD7Pvl8nnx+nZOTEwCWlpdwO10r5uXvLy8pQqObXEMdkJienra+aVdXF9nsDOVyKaj8crnM8+dZ4vGuwC8Ucnj27GnLzetFGBC4yK5G4vXrRQYGBqzMEokEt4ZvMTw8TE9Pj2VLpVIsLv7RsHmLh0i3PIGLJLwjj4WFBSYmJuj9pNd6fiORCDd6bzA+Ps78wjye57XNvE7gFGWMptqLGntnfV7TOKp+YY6OjqRUKsnh4aGIiMRiMUkkuiUajdVvB8Yq9vOdudb0lNa6RdO8SKa6VBaZRjEYOfsxkPYtvo73Hyo1gcFS+Xc5AAAAAElFTkSuQmCC');
            mask-image: url('data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACAAAAARCAYAAAC8XK78AAADMElEQVR4nJWWTU9bRxSGz1zj+iLZOF1gpCSb0FLhqIYuajZhD9sGaNJiVk26Sv9Ak0pps0hYFGfdsElNYFvS8KVGwj+hAalhAYKljb1AXArXEjNPF8bXHrBNeqSRZs7HO++Ze2bOVVqfIv9XlIgSJUo5IiKCGIHqTLD9pCW6ElEiHXXPy8VxnGBujJHjk39FEOns7KzbVNV2xqx1DkoJgnQELFUtvmpoTEApJUqUHBwcyNraqqyursnm5qaUSiVBkER3QlKpz2VkZERGR0flypWPBUEwXMhNNSaMiGh9itYabTTGmHNDA2CMYXZ2lr7P+jgLw3VdkjeTJG8mcV030Pf1fcqLF7+hdTW2OW51aKNpQ6AK4HkemUwm2CAS+YiHD39kb2+Pmuzu7vLop0dEIpHAL5OZxPMOzxJoTsIi0MypUqkwNjYWgIbDHeTmcgBUKj7r+XXevv0L3/cBmJ9/RTgcDvxv3/4K3/eDhC4hYBsBnjz5JQATESYnvwVgZ2eHdDqNiHDnztccHx8HpzE1NWXFPP75cfAZP5gAwNbWFrFYzAJbXl4C4O43dwPdgx8esF/aZ+7VHAArKytWTDQa5f37f5qS0LoNgWw2awE5jsO7d38DkEwmLX0i0U1/fz8AGxsbhEIhK3Zm5tfmBIymfrHPSTwet9bGGCkUiiIiMvjFoKXf3y/J4OCAiIgUi0XRWrfFsqRZEQIUi0WuX79mZXLv3ndBDQwNDQX6dPpLtre3Abj//X0r5uq1qxQKhZYnINq0LsJcLmeBua7Lmzd/AuD7Pvl8nnx+nZOTEwCWlpdwO10r5uXvLy8pQqObXEMdkJienra+aVdXF9nsDOVyKaj8crnM8+dZ4vGuwC8Ucnj27GnLzetFGBC4yK5G4vXrRQYGBqzMEokEt4ZvMTw8TE9Pj2VLpVIsLv7RsHmLh0i3PIGLJLwjj4WFBSYmJuj9pNd6fiORCDd6bzA+Ps78wjye57XNvE7gFGWMptqLGntnfV7TOKp+YY6OjqRUKsnh4aGIiMRiMUkkuiUajdVvB8Yq9vOdudb0lNa6RdO8SKa6VBaZRjEYOfsxkPYtvo73Hyo1gcFS+Xc5AAAAAElFTkSuQmCC');
            -webkit-mask-size: contain;
            mask-size: contain;
            -webkit-mask-repeat: no-repeat;
            mask-repeat: no-repeat;
            -webkit-mask-position: center;
            mask-position: center;
        }}
        
        button[data-testid="baseButton-secondary"]:has(p:contains("ID_VIEW_EYE")):hover::before {{
             background-color: {theme['bg_color']} !important;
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
        div[data-baseweb="tooltip"], div[role="tooltip"], div[data-baseweb="popover"], div[role="dialog"] {{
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

        /* Sidebar Toggle Button Visibility on Dark Themes */
        [data-testid="collapsedControl"] {{
            background-color: {theme['secondary_bg_color']} !important;
            color: {theme['accent_color']} !important;
            border: 1px solid {theme['accent_color']} !important;
            opacity: 0.8 !important;
            border-radius: 50% !important;
            box-shadow: 0 0 5px rgba(0,0,0,0.5) !important;
            transition: all 0.2s ease-in-out !important;
        }}
        [data-testid="collapsedControl"]:hover {{
            opacity: 1.0 !important;
            transform: scale(1.1) !important;
            box-shadow: 0 0 8px {theme['accent_color']} !important;
        }}
        [data-testid="collapsedControl"] svg {{
            fill: {theme['accent_color']} !important;
            stroke: {theme['accent_color']} !important;
        }}


        
         /* Inputs */
        .stTextInput, .stNumberInput, .stSelectbox, .stSlider {{
            color: {theme['text_color']};
        }}
        .stSelectbox > div > div {{
             background-color: {theme['bg_color']};
             color: {theme['text_color']};
        }}
        
        /* OVERRIDE INTERNAL STREAMLIT VARIABLES FOR DATAFRAMES */
        :root {{
            --secondary-background-color: {theme['secondary_bg_color']};
            --text-color: {theme['text_color']};
        }}
        
        [data-testid="stDataFrame"] > div,
        [data-testid="stDataFrame"] canvas {{
            background-color: {theme['bg_color']} !important;
            color: {theme['text_color']} !important;
        }}
        
        /* File Uploader Styling */
        [data-testid='stFileUploader'] {{
            background-color: {theme['bg_color']};
            border-radius: 5px;
            padding: 10px !important; /* Relaxed padding */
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
            margin-bottom: -1rem !important; /* Relaxed margin */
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
        
        /* Styled File Uploader Button (Match Refresh Button) */
        [data-testid='stFileUploader'] button {{
             font-size: 0.8rem !important; /* Slightly larger */
             font-weight: bold !important;
             background-color: transparent !important;
             border: 1px solid {theme['accent_color']} !important;
             color: {theme['text_color']} !important;
             border-radius: 4px; 
             padding: 0.2rem 0.5rem !important; /* Restore some padding */
             line-height: 1.2 !important;
             min-height: 0px !important;
             height: auto !important;
        }}
        [data-testid='stFileUploader'] button:hover {{
             background-color: {theme['accent_color']} !important;
             color: {theme['bg_color']} !important;
             border-color: {theme['accent_color']} !important;
        }}
        
        /* Compact File Uploader Dropzone */
        [data-testid='stFileUploader'] section {{
            padding: 0.5rem !important; /* Relaxed dropzone padding */
            min-height: 0px !important;
        }}
        
        /* Reduce text size in uploader */
        [data-testid='stFileUploader'] small {{
            display: none; /* Hide 'Limit 200MB' text */
        }}
        [data-testid='stFileUploader'] span {{
            font-size: 0.8rem !important; /* Slightly larger */
        }}
        
        /* Small headers in sidebar */
        section[data-testid="stSidebar"] h1 {{
            font-size: 1.1rem !important;
            margin-bottom: 0.2rem !important;
        }}
        section[data-testid="stSidebar"] h2 {{
             font-size: 1.0rem !important;
             margin-bottom: 0.2rem !important;
        }}
        
        /* Minimize slider padding */
        .stSlider {{
            padding-top: 0rem !important;
            padding-bottom: 0rem !important;
        }}
        
        /* Hide Streamlit Header Decoration and Footer */
        header {{background: transparent !important;}}
        div[data-testid="stDecoration"] {{visibility: hidden;}}
        #MainMenu {{visibility: hidden;}}
        footer {{visibility: hidden;}}
        
            padding-left: 0.5rem !important;
            padding-right: 0.5rem !important;
        }}

        /* Reduce Widget Spacing */
        .stElementContainer {{
            margin-bottom: -0.2rem !important;
        }}
        
        /* Styled File Uploader Button (Match Refresh Button) */
        [data-testid='stFileUploader'] button {{
             font-size: 0.8rem !important; /* Slightly larger */
             font-weight: bold !important;
             background-color: transparent !important;
             border: 1px solid {theme['accent_color']} !important;
             color: {theme['text_color']} !important;
             border-radius: 4px; 
             padding: 0.2rem 0.5rem !important; /* Restore some padding */
             line-height: 1.2 !important;
             min-height: 0px !important;
             height: auto !important;
        }}
        [data-testid='stFileUploader'] button:hover {{
             background-color: {theme['accent_color']} !important;
             color: {theme['bg_color']} !important;
             border-color: {theme['accent_color']} !important;
        }}
        
        /* Compact File Uploader Dropzone */
        [data-testid='stFileUploader'] section {{
            padding: 0.5rem !important; /* Relaxed dropzone padding */
            min-height: 0px !important;
        }}
        
        /* Reduce text size in uploader */
        [data-testid='stFileUploader'] small {{
            display: none; /* Hide 'Limit 200MB' text */
        }}
        [data-testid='stFileUploader'] span {{
            font-size: 0.8rem !important; /* Slightly larger */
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


st.title("BridgeMS beta version 0.1")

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
if 'pp_show_original' not in st.session_state:
    st.session_state['pp_show_original'] = False

# Deconvolution defaults
if 'deconv_variance_threshold' not in st.session_state:
    st.session_state['deconv_variance_threshold'] = 5.0
if 'deconv_noise_offset' not in st.session_state:
    st.session_state['deconv_noise_offset'] = 1.0
if 'deconv_min_area' not in st.session_state:
    st.session_state['deconv_min_area'] = 0.0
if 'deconv_baseline_threshold' not in st.session_state:
    st.session_state['deconv_baseline_threshold'] = 0.0
if 'deconv_window_expansion' not in st.session_state:
    st.session_state['deconv_window_expansion'] = 3

# Identification defaults
if 'id_column' not in st.session_state:
    st.session_state['id_column'] = "DB5-like"
if 'id_ri_penalty' not in st.session_state:
    st.session_state['id_ri_penalty'] = "standard"
if 'id_exclude_by_kingdom' not in st.session_state:
    st.session_state['id_exclude_by_kingdom'] = True
if 'id_kingdom' not in st.session_state:
    st.session_state['id_kingdom'] = "plant"
if 'id_forward_score' not in st.session_state:
    st.session_state['id_forward_score'] = 800
if 'id_reverse_score' not in st.session_state:
    st.session_state['id_reverse_score'] = 850
if 'id_library_choice' not in st.session_state:
    st.session_state['id_library_choice'] = "Global library"
if 'sidebar_collapsed_flag' not in st.session_state:
    st.session_state['sidebar_collapsed_flag'] = False
if 'library_matcher' not in st.session_state:
    st.session_state['library_matcher'] = None
if 'explicit_comp_id' not in st.session_state:
    st.session_state['explicit_comp_id'] = None
if 'last_clicked_rt' not in st.session_state:
    st.session_state['last_clicked_rt'] = None
if 'last_selected_row' not in st.session_state:
    st.session_state['last_selected_row'] = None

# Cache the library matcher to avoid rebuilding the sparse matrix
@st.cache_resource
def get_library_matcher(lib_path):
    if not os.path.exists(lib_path):
        return None
    df = pd.read_pickle(lib_path)
    return LibraryMatcher(df)

if 'cache_cleared_v2' not in st.session_state:
    get_library_matcher.clear()
    st.session_state['library_matcher'] = None
    st.session_state['cache_cleared_v2'] = True

# Initialize matcher if needed
if st.session_state['library_matcher'] is None and st.session_state['id_library_choice'] == "Global library":
    lib_path = "MassSpecLibs/global_MS_lib.pkl"
    st.session_state['library_matcher'] = get_library_matcher(lib_path)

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

        # DECONVOLUTION
        try:
            if hasattr(l, 'compressed_matrix') and l.compressed_matrix is not None:
                dec = Deconvoluter(l.compressed_matrix, l.retention_times, l.mz_axis)
                peaks, df = dec.deconvolute(
                    variance_threshold=st.session_state['deconv_variance_threshold'],
                    noise_offset=st.session_state['deconv_noise_offset'],
                    minimum_area_threshold=st.session_state['deconv_min_area'],
                    baseline_threshold=st.session_state['deconv_baseline_threshold'],
                    window_expansion=st.session_state['deconv_window_expansion']
                )
                l.deconv_peaks = peaks
                l.deconv_df = df
        except Exception as e:
            st.error(f"Deconvolution failed: {e}")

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

# Cache the library load to avoid reloading on every interaction
@st.cache_data
def load_global_library(path):
    df = pd.read_pickle(path)
    
    def calc_mean(lst):
        if isinstance(lst, list) and len(lst) > 0:
            return round(sum(lst) / len(lst), 1)
        return ""
        
    for col in ['DB1-like', 'DB5-like', 'DBWax-like']:
        if col in df.columns:
            new_col = f"{col.split('-')[0]} RI"
            df[new_col] = df[col].apply(calc_mean)
            
    return df

@st.dialog("Library Viewer", width="large")
def view_library_dialog(library_choice, theme):
    if library_choice == "Global library":
        lib_path = "MassSpecLibs/global_MS_lib.pkl"
        if not os.path.exists(lib_path):
            os.makedirs(os.path.dirname(lib_path), exist_ok=True)
            pd.DataFrame(columns=[
                'Name', 'CAS', 'Formula', 'MW', 'InChiKey', 
                'DB1-like', 'DB5-like', 'DBWax-like', 'mz', 'intensity', 'nist_ri_extracted'
            ]).to_pickle(lib_path)
            
        try:
            df = load_global_library(lib_path)
            if df.empty:
                st.info("Library empty. Load MSP file to start. You may start with the freely available MONA library included in this edition (MassSpecLibs/MoNA-export-gc-ms-Spectra.MSP), which includes about 19k entries. \n\nNOTE: The system will then attempt to retrieve retention index data (RI) for all compounds. This may be a lengthy process (up to 24h).")
            
            if st.session_state.get('library_append_success'):
                st.success(f"Successfully appended {st.session_state['library_append_success']} records!")
                st.session_state['library_append_success'] = None
                
            # Top header for corner button
            _, c_head_right = st.columns([3, 1])
            with c_head_right:
                if st.button("➕", help="Append spectral library", use_container_width=True):
                    st.session_state['show_append_uploader'] = not st.session_state.get('show_append_uploader', False)
                    
            if st.session_state.get('show_append_uploader', False):
                if not st.session_state.get('nist_terms_approved', False):
                    st.warning(
                        "Appending a mass spec library (MONA or others) will be followed by an extraction of retention index values (RI) from the NIST WebBook (https://webbook.nist.gov/chemistry/). \n\n"
                        "By clicking \"I approve\" below, you confirm that:\n"
                        "- You understand that this software automates the retrieval of Retention Index (RI) data directly from the public NIST Chemistry WebBook.\n"
                        "- You acknowledge that the NIST Chemistry WebBook compilation is protected by U.S. copyright (15 U.S.C. § 290e), and agree to comply with NIST's Terms of Service regarding data access.\n"
                        "- You confirm that your retrieval and use of this data is strictly for non-commercial, academic research purposes\n"
                        "- You accept full responsibility for the network requests initiated by the local machine and IP address. I understand that the tool acts only as a conduit for your personal data retrieval and not for further distribution"
                    )
                    c1, c2 = st.columns(2)
                    with c1:
                        if st.button("I approve", type="primary"):
                            st.session_state['nist_terms_approved'] = True
                            st.rerun(scope="fragment")
                    with c2:
                        if st.button("I do not approve"):
                            st.session_state['show_append_uploader'] = False
                            st.rerun(scope="fragment")
                else:
                    uploaded_msp = st.file_uploader("Upload MSP file to append", type=['msp'], key="append_lib_uploader")
                    if uploaded_msp is not None:
                        with st.spinner("Parsing MSP file..."):
                            # Save temp file
                            temp_dir = tempfile.mkdtemp()
                            temp_path = os.path.join(temp_dir, uploaded_msp.name)
                            with open(temp_path, "wb") as f:
                                f.write(uploaded_msp.getbuffer())
                            
                            try:
                                # Parse new records
                                new_df = parse_msp(temp_path)
                                if not new_df.empty:
                                    
                                    # Append to existing and save back to pickle
                                    df = new_df if df.empty else pd.concat([df, new_df], ignore_index=True)
                                    df.to_pickle(lib_path)
                                    
                                    # Clear cache so it reloads fresh
                                    load_global_library.clear()
                                    st.session_state['show_append_uploader'] = False
                                    st.session_state['library_append_success'] = len(new_df)
                                    st.rerun(scope="fragment")
                                else:
                                    st.warning("No valid records found in the uploaded MSP file.")
                            except Exception as e:
                                st.error(f"Error parsing MSP file: {str(e)}")
                            finally:
                                # Cleanup
                                if os.path.exists(temp_path):
                                    os.remove(temp_path)

            # Use columns to split viewer 50/50
            col_list, col_spec = st.columns([1, 1])
            
            with col_list:
                st.markdown("### Entries")
                
                ri_cols = [c for c in ['DB1 RI', 'DB5 RI', 'DBWax RI'] if c in df.columns]
                num_with_ri = df[ri_cols].replace("", pd.NA).notna().any(axis=1).sum() if ri_cols else 0
                st.write(f"{len(df)} entries; {num_with_ri} with RI")
                
                # Order as requested: Name, CAS, RI averages, InChiKey, Formula
                display_cols = ['Name', 'CAS', 'DB1 RI', 'DB5 RI', 'DBWax RI', 'InChiKey', 'Formula']
                # Ensure columns exist to avoid KeyError if library is missing some
                actual_cols = [c for c in display_cols if c in df.columns]
                display_df = df[actual_cols]
                
                # Render selectable dataframe
                def alternate_styler(s):
                    # For performance, only generate two distinct row colors
                    c1 = theme['bg_color']
                    c2 = theme['secondary_bg_color']
                    tc = theme['text_color']
                    # Creates alternating background colors globally with explicit high-contrast text color
                    return [f'background-color: {c1}; color: {tc}' if i % 2 == 0 else f'background-color: {c2}; color: {tc}' for i in range(len(s))]
                
                # Apply column-wise which is remarkably faster than row-wise iteration
                styled_df = display_df.style.apply(alternate_styler, axis=0)

                event = st.dataframe(
                    styled_df,
                    on_select="rerun",
                    selection_mode="single-row",
                    use_container_width=True,
                    hide_index=True,
                    height=500
                )
                
            with col_spec:
                st.markdown("### Mass Spectrum")
                if event and "selection" in event and event["selection"]["rows"]:
                    selected_idx = event["selection"]["rows"][0]
                    record = df.iloc[selected_idx]
                    
                    st.write(f"**Name:** {record.get('Name', 'Unknown')}")
                    st.write(f"**Formula:** {record.get('Formula', 'N/A')} | **MW:** {record.get('MW', 'N/A')} | **CAS:** {record.get('CAS', 'N/A')}")
                    
                    # Display RI info
                    db1_ri = record.get('DB1 RI', '')
                    db5_ri = record.get('DB5 RI', '')
                    wax_ri = record.get('DBWax RI', '')
                    st.write(f"**Average RIs** — DB-1: {db1_ri} | DB-5: {db5_ri} | DB-Wax: {wax_ri}")
                    
                    mz_array = record.get('mz')
                    int_array = record.get('intensity')
                    
                    if isinstance(mz_array, np.ndarray) and len(mz_array) > 0 and isinstance(int_array, np.ndarray) and len(int_array) > 0:
                        rel_int = (int_array / np.max(int_array)) * 100
                        
                        fig = go.Figure()
                        fig.add_trace(go.Bar(
                            x=mz_array,
                            y=rel_int,
                            marker_color=theme['primary_line'],
                            width=0.4,
                            hovertext=[f"m/z: {m:.1f}<br>Rel: {r:.1f}%" for m, r in zip(mz_array, rel_int)],
                            showlegend=False
                        ))
                        
                        # Add peak labels
                        p_mz, p_int, p_lbl = find_major_peaks(mz_array, rel_int, threshold=1.0, distance=10.0)
                        if p_mz:
                            fig.add_trace(go.Scatter(
                                x=p_mz,
                                y=p_int,
                                mode='text',
                                text=p_lbl,
                                textposition='top center',
                                textfont=dict(size=11, color=theme['accent_color']),
                                hoverinfo='skip',
                                showlegend=False
                            ))
                            
                        fig.update_layout(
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
                                gridcolor=theme['grid_color'],
                                zerolinecolor=theme['grid_color']
                            ),
                            margin=dict(l=0, r=0, t=30, b=0),
                            height=350,
                            hovermode="x unified"
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.warning("No spectral data available for this entry.")
                else:
                    st.info("Select a row on the left to view its spectrum.")
                    
        except Exception as e:
            st.error(f"Failed to load library: {e}")
            
    else:
        st.info("Loading custom library is not yet implemented.")

def load_ms_file(uploaded_file):
    """Helper to save and load a MS file."""
    if uploaded_file is None:
        return None
    
    ext = os.path.splitext(uploaded_file.name)[1]
    if not ext: ext = ".cdf"
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_file_path = tmp_file.name
    
    try:
        loader = get_loader(tmp_file_path)
        loader.load()
        return loader
    except Exception as e:
        st.error(f"Error loading file {uploaded_file.name}: {e}")
        return None

@st.dialog("Extract Data", width="large")
def extract_data_to_excel():
    loader = st.session_state.get('loader')
    matcher = st.session_state.get('library_matcher')
    
    if not loader or not hasattr(loader, 'deconv_peaks') or not loader.deconv_peaks:
        st.warning("No data or deconvoluted peaks available to extract.")
        return
        
    if not matcher:
        st.warning("Library matcher not loaded. Cannot identify compounds.")
        return

    st.write("Extracting data and performing library matches for all components...")
    
    progress_bar = st.progress(0)
    
    rows = []
    total_peaks = len(loader.deconv_peaks)
    
    for i, peak in enumerate(loader.deconv_peaks):
        comp_id = peak['Peak_ID']
        rt = peak['RT'] / 60.0
        ri = peak.get('RI', np.nan)
        area = peak['Area']
        
        comp_spectrum = peak['Spectrum']
        mask_s = loader.mz_axis >= 39.0
        comp_mz = loader.mz_axis[mask_s]
        comp_int = comp_spectrum[mask_s].copy()
        
        # Scale to base peak = 100% (standard MS format)
        if len(comp_int) > 0 and np.max(comp_int) > 0:
            comp_int = (comp_int / np.max(comp_int)) * 100.0
        
        mz_dict = {str(mz_val): 0.0 for mz_val in range(30, 401)}
        for p_mz, p_int in zip(comp_mz, comp_int):
            mz_round = int(round(p_mz))
            if 30 <= mz_round <= 400:
                mz_dict[str(mz_round)] += float(p_int)
                
        has_matches = False
        
        if len(comp_mz) > 0 and np.max(comp_int) > 0:
            results_df = matcher.match_component(
                comp_mz, 
                comp_int,
                forward_threshold=st.session_state.get('id_forward_score', 800),
                reverse_threshold=st.session_state.get('id_reverse_score', 850),
                comp_ri=ri,
                id_column=st.session_state.get('id_column', 'DB5-like'),
                ri_penalty=st.session_state.get('id_ri_penalty', 'standard')
            )
            
            if not results_df.empty:
                has_matches = True
                for _, row in results_df.iterrows():
                    ri_match_str = row.get('RI Verified', '')
                    try:
                        ri_match_num = float(ri_match_str)
                    except (ValueError, TypeError):
                        ri_match_num = ri_match_str
                        
                    row_dict = {
                        "global_peak_ID": "",
                        "sample file": st.session_state.get('file_name', 'Unknown'),
                        "sample_peak_ID": comp_id,
                        "Retention time": float(f"{rt:.3f}"),
                        "Retention index": float(f"{ri:.1f}") if pd.notna(ri) else "",
                        "area": float(f"{area:.1f}"),
                        "Suggested ID": row.get('Name', 'Unknown'),
                        "CAS": row.get('CAS', ''),
                        "InChiKey": row.get('InChiKey', ''),
                        "corresponding forward match": row.get('Forward_Score', ''),
                        "corresponding reverse match": row.get('Reverse_Score', ''),
                        "RI match": ri_match_num
                    }
                    row_dict.update(mz_dict)
                    rows.append(row_dict)
        
        if not has_matches:
            row_dict = {
                "global_peak_ID": "",
                "sample file": st.session_state.get('file_name', 'Unknown'),
                "sample_peak_ID": comp_id,
                "Retention time": float(f"{rt:.3f}"),
                "Retention index": float(f"{ri:.1f}") if pd.notna(ri) else "",
                "area": float(f"{area:.1f}"),
                "Suggested ID": "unknown",
                "CAS": "",
                "InChiKey": "",
                "corresponding forward match": "",
                "corresponding reverse match": "",
                "RI match": ""
            }
            row_dict.update(mz_dict)
            rows.append(row_dict)
            
        progress_bar.progress((i + 1) / total_peaks)
        
    df_extract = pd.DataFrame(rows)
    import io
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
        df_extract.to_excel(writer, index=False, sheet_name='peaks')
    excel_data = buffer.getvalue()
    
    st.success("Extraction complete!")
    st.download_button(
        label="⭳",
        help="Download Excel",
        data=excel_data,
        file_name=f"{st.session_state.get('file_name', 'extract')}_results.xlsx",
        mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        use_container_width=True
    )

@st.dialog("Batch Analysis Progress", width="large")
def run_batch_analysis(alkane_std_path, cdf_paths):
    import gc
    out_excel_path = "batch_results.xlsx"
    if st.session_state.get('file_name'):
        out_excel_path = f"{st.session_state.get('file_name', 'batch')}_batch_results.xlsx"
        
    # Remove previous batch result if exists
    if os.path.exists(out_excel_path):
        os.remove(out_excel_path)
        
    matcher = st.session_state.get('library_matcher')
    if not matcher:
        st.error("Library matcher not loaded. Cannot identify compounds.")
        return
        
    st.write(f"Starting batch analysis for {len(cdf_paths)} files...")
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # 1. Load Alkane Standard
    if alkane_std_path:
        status_text.text("Processing Alkane Standard...")
        try:
            std_loader = get_loader(alkane_std_path)
            std_loader.load()
            analyzer = AlkaneStandardAnalyzer("MassSpecLibs/alkanes.MSP")
            st.session_state['ri_markers'] = analyzer.identify_alkanes(std_loader)
            del std_loader
            gc.collect()
        except Exception as e:
            st.error(f"Error processing Alkane Standard: {e}")
            return
            
        if not st.session_state.get('ri_markers'):
            st.warning("Alkane Standard processed but no markers identified. Continuing without RI.")
    else:
        st.session_state['ri_markers'] = {}
        
    total_files = len(cdf_paths)
    for i, file_path in enumerate(cdf_paths):
        file_name = os.path.basename(file_path)
        status_text.text(f"Processing File {i+1}/{total_files}: {file_name}")
        
        try:
            l = get_loader(file_path)
            l.load()
            
            rt, tic = l.get_tic()
            if len(rt) == 0:
                st.warning(f"No data in {file_name}. Skipping.")
                continue
                
            min_rt = np.min(rt) / 60.0 # Convert to minutes
            max_rt = np.max(rt) / 60.0 # Convert to minutes
            cutoff_start = st.session_state.get('pp_cutoff_start', float(min_rt))
            cutoff_end = st.session_state.get('pp_cutoff_end', float(max_rt))
            
            if st.session_state.get('pp_compression', 0) > 0:
                 l.compress(
                     st.session_state['pp_compression'],
                     min_rt=cutoff_start * 60.0,
                     max_rt=cutoff_end * 60.0
                 )
            if st.session_state.get('pp_remove_contaminants'):
                 l.apply_common_contaminants_removal()
            if st.session_state.get('pp_noise_window', 0) > 0:
                 l.apply_noise_reduction(st.session_state['pp_noise_window'])
            if st.session_state.get('pp_bleed_peak_size', 0) > 0:
                 l.apply_column_bleed_correction(st.session_state['pp_bleed_peak_size'])
            if st.session_state.get('pp_spectral_cleaning', 0) > 0:
                 l.apply_spectral_cleaning(st.session_state['pp_spectral_cleaning'])
                 
            try:
                # We should mimic the main pipeline logic, only auto-calculating if the session state is missing
                # But since the main pipeline defines it in session state already, we prioritize the user's setting.
                if 'deconv_baseline_threshold' not in st.session_state:
                    from src.deconvolution import estimate_baseline_noise
                    rt_comp, tic_comp = l.get_tic()
                    auto_thresh = estimate_baseline_noise(tic_comp)
                    baseline_thresh = float(max(0.0, min(auto_thresh, np.max(tic_comp) * 0.5)))
                else:
                    baseline_thresh = st.session_state['deconv_baseline_threshold']
                
                if hasattr(l, 'compressed_matrix') and l.compressed_matrix is not None:
                    dec = Deconvoluter(l.compressed_matrix, l.retention_times, l.mz_axis)
                    peaks, _ = dec.deconvolute(
                        variance_threshold=st.session_state.get('deconv_variance_threshold', 5.0),
                        noise_offset=st.session_state.get('deconv_noise_offset', 1.0),
                        minimum_area_threshold=st.session_state.get('deconv_min_area', 0.0),
                        baseline_threshold=baseline_thresh,
                        window_expansion=st.session_state.get('deconv_window_expansion', 3)
                    )
                    l.deconv_peaks = peaks
            except Exception as e:
                st.error(f"Deconvolution failed for {file_name}: {e}")
                continue
                
            if hasattr(l, 'deconv_peaks') and l.deconv_peaks:
                rows = []
                for peak in l.deconv_peaks:
                    comp_id = peak['Peak_ID']
                    rt_val = peak['RT'] / 60.0
                    
                    ri = np.nan
                    if st.session_state.get('ri_markers'):
                        ri = calculate_retention_index(rt_val, st.session_state['ri_markers'])
                        
                    area = peak['Area']
                    
                    comp_spectrum = peak['Spectrum']
                    mask_s = l.mz_axis >= 39.0
                    comp_mz = l.mz_axis[mask_s]
                    comp_int = comp_spectrum[mask_s].copy()
                    
                    # Scale to base peak = 100% (standard MS format)
                    if len(comp_int) > 0 and np.max(comp_int) > 0:
                        comp_int = (comp_int / np.max(comp_int)) * 100.0
                    
                    mz_dict = {str(mz_val): 0.0 for mz_val in range(30, 401)}
                    for p_mz, p_int in zip(comp_mz, comp_int):
                        mz_round = int(round(p_mz))
                        if 30 <= mz_round <= 400:
                            mz_dict[str(mz_round)] += float(p_int)
                            
                    has_matches = False
                    if len(comp_mz) > 0 and np.max(comp_int) > 0:
                        results_df = matcher.match_component(
                            comp_mz, 
                            comp_int,
                            forward_threshold=st.session_state.get('id_forward_score', 800),
                            reverse_threshold=st.session_state.get('id_reverse_score', 850),
                            comp_ri=ri,
                            id_column=st.session_state.get('id_column', 'DB5-like'),
                            ri_penalty=st.session_state.get('id_ri_penalty', 'standard')
                        )
                        if not results_df.empty:
                            has_matches = True
                            for _, row in results_df.iterrows():
                                ri_match_str = row.get('RI Verified', '')
                                try:
                                    ri_match_num = float(ri_match_str)
                                except (ValueError, TypeError):
                                    ri_match_num = ri_match_str
                                    
                                row_dict = {
                                    "global_peak_ID": "",
                                    "sample file": file_name,
                                    "sample_peak_ID": comp_id,
                                    "Retention time": float(f"{rt_val:.3f}"),
                                    "Retention index": float(f"{ri:.1f}") if pd.notna(ri) else "",
                                    "area": float(f"{area:.1f}"),
                                    "Suggested ID": row.get('Name', 'Unknown'),
                                    "CAS": row.get('CAS', ''),
                                    "InChiKey": row.get('InChiKey', ''),
                                    "corresponding forward match": row.get('Forward_Score', ''),
                                    "corresponding reverse match": row.get('Reverse_Score', ''),
                                    "RI match": ri_match_num
                                }
                                row_dict.update(mz_dict)
                                rows.append(row_dict)
                    if not has_matches:
                        row_dict = {
                            "global_peak_ID": "",
                            "sample file": file_name,
                            "sample_peak_ID": comp_id,
                            "Retention time": float(f"{rt_val:.3f}"),
                            "Retention index": float(f"{ri:.1f}") if pd.notna(ri) else "",
                            "area": float(f"{area:.1f}"),
                            "Suggested ID": "unknown",
                            "CAS": "",
                            "InChiKey": "",
                            "corresponding forward match": "",
                            "corresponding reverse match": "",
                            "RI match": ""
                        }
                        row_dict.update(mz_dict)
                        rows.append(row_dict)
                        
                df_extract = pd.DataFrame(rows)
                if os.path.exists(out_excel_path):
                    with pd.ExcelWriter(out_excel_path, engine='openpyxl', mode='a', if_sheet_exists='overlay') as writer:
                        df_extract.to_excel(writer, sheet_name='peaks', index=False, header=False, startrow=writer.sheets['peaks'].max_row)
                else:
                    df_extract.to_excel(out_excel_path, sheet_name='peaks', index=False)
                
        except Exception as e:
            st.error(f"Error processing {file_name}: {e}")
        
        del l
        gc.collect()
        
        progress_bar.progress((i + 1) / total_files)
        
    status_text.text("Batch analysis complete, applying global alignment...")
    if os.path.exists(out_excel_path):
        try:
            from src.alignment import align_batch_peaks
            align_batch_peaks(out_excel_path)
            status_text.text("Global alignment complete!")
        except Exception as e:
            st.error(f"Alignment failed: {e}")
            
        with open(out_excel_path, 'rb') as f:
            st.download_button(
                label="⭳",
                help="Download Full Batch Excel",
                data=f.read(),
                file_name=out_excel_path,
                mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                use_container_width=True
            )


# Sidebar for file upload
with st.sidebar:
    st.markdown("### Upload Data")
    uploaded_file = st.file_uploader("Primary File (CDF)", type=["cdf", "mzxml", "mzml", "xml", "CDF", "MZXML", "MZML", "XML"], key="primary_uploader")
    uploaded_file_compare = st.file_uploader("Compare File (Optional)", type=["cdf", "mzxml", "mzml", "xml", "CDF", "MZXML", "MZML", "XML"], key="compare_uploader")
    uploaded_std = st.file_uploader("Standard Sample (Alkane)", type=["cdf", "mzxml", "mzml", "xml", "CDF", "MZXML", "MZML", "XML"], key="std_uploader")

    # AUTO-LOAD TEST DATA
    if 'auto_loaded' not in st.session_state:
        import os
        class DummyFile:
            def __init__(self, path):
                with open(path, "rb") as f:
                    self.data = f.read()
                self.name = os.path.basename(path)
                self.size = len(self.data)
                self.is_dummy = True
            def getvalue(self):
                return self.data
                
        auto_file = "testdata/lg_6_194.CDF"
        auto_std = "testdata/alkanestd_10.CDF"
        
        if os.path.exists(auto_file):
            uploaded_file = DummyFile(auto_file)
        if os.path.exists(auto_std):
            uploaded_std = DummyFile(auto_std)
            
        st.session_state['auto_loaded'] = True

    # Load Standard File
    if uploaded_std is not None:
        std_sig = f"{uploaded_std.name}_{getattr(uploaded_std, 'size', 0)}"
        if st.session_state.get('std_file_sig') != std_sig:
            std_loader = load_ms_file(uploaded_std)
            if std_loader:
                st.session_state['std_loader'] = std_loader
                st.session_state['std_filename'] = uploaded_std.name
                st.session_state['std_file_sig'] = std_sig
                st.session_state['std_auto_load'] = getattr(uploaded_std, 'is_dummy', False)
                
                # Analyze!
                with st.spinner("Analyzing Alkane Standard..."):
                    analyzer = AlkaneStandardAnalyzer("MassSpecLibs/alkanes.MSP")
                    markers = analyzer.identify_alkanes(std_loader)
                    st.session_state['ri_markers'] = markers
    else:
        if st.session_state.get('std_loader') is not None and not st.session_state.get('std_auto_load', True):
            st.session_state['std_loader'] = None
            st.session_state['std_filename'] = None
            st.session_state['std_file_sig'] = None
            st.session_state['std_auto_load'] = False
            st.session_state['ri_markers'] = {}
            st.rerun()

    # Persistent Display of Alkane Status
    if st.session_state.get('std_filename'):
        markers = st.session_state.get('ri_markers')
        if markers:
            st.success(f"Alkane Standard Active: {len(markers)} markers verified.")
        else:
            st.warning("Alkane Standard Active: but no markers identified.")


                        
    # Load Primary File
    if uploaded_file is not None:
        file_sig = f"{uploaded_file.name}_{getattr(uploaded_file, 'size', 0)}"
        if st.session_state.get('primary_file_sig') != file_sig:
            loader = load_ms_file(uploaded_file)
            if loader:
                st.session_state['loader'] = loader
                st.session_state['file_name'] = uploaded_file.name
                st.session_state['primary_file_sig'] = file_sig
                st.session_state['from_auto_load'] = getattr(uploaded_file, 'is_dummy', False)
                st.session_state['selected_scan_idx'] = 0 
                st.session_state['zoom_uid'] = str(uuid.uuid4()) # Reset zoom on new file 
                
                # Flag to collapse sidebar and trigger a full rerun to apply set_page_config
                st.session_state['sidebar_collapsed_flag'] = True
                
                # Update cutoff end to max RT
                try:
                    rt, _ = loader.get_tic()
                    # Reset cutoffs to full range by default
                    min_rt = np.min(rt) / 60.0 # Convert to minutes
                    max_rt = np.max(rt) / 60.0 # Convert to minutes
                    
                    st.session_state['pp_cutoff_start'] = float(min_rt)
                    st.session_state['pp_cutoff_end'] = float(max_rt)
                    
                    # Auto-calculate baseline noise threshold
                    from src.deconvolution import estimate_baseline_noise
                    rt, tic = loader.get_tic()
                    auto_thresh = estimate_baseline_noise(tic)
                    st.session_state['deconv_baseline_threshold'] = float(max(0.0, min(auto_thresh, np.max(tic) * 0.5)))
                except Exception as e:
                    st.error(f"Error calculating max RT and baseline: {e}") 
                    
                # Apply Compression & Cutoffs
                if st.session_state['pp_compression'] > 0:
                     with st.spinner("Processing (Compression + Cutoffs)..."):
                        # Run pipeline
                        run_pipeline('loader')
    else:
        if st.session_state.get('loader') is not None and not st.session_state.get('from_auto_load', True):
            st.session_state['loader'] = None
            st.session_state['file_name'] = None
            st.session_state['primary_file_sig'] = None
            st.session_state['from_auto_load'] = False
            st.session_state['selected_scan_idx'] = 0
            st.rerun()



    # Load Compare File
    if uploaded_file_compare is not None:
        comp_sig = f"{uploaded_file_compare.name}_{getattr(uploaded_file_compare, 'size', 0)}"
        if st.session_state.get('compare_file_sig') != comp_sig:
            loader_compare = load_ms_file(uploaded_file_compare)
            if loader_compare:
                st.session_state['loader_compare'] = loader_compare
                st.session_state['file_name_compare'] = uploaded_file_compare.name
                st.session_state['compare_file_sig'] = comp_sig
                
                # Apply Compression to Compare File too
                # Use same target and cutoffs
                if st.session_state['pp_compression'] > 0:
                     # Run pipeline
                     run_pipeline('loader_compare')

    else:
        # Clear comparison if removed
        if st.session_state.get('loader_compare') is not None:
            st.session_state['loader_compare'] = None
            st.session_state['file_name_compare'] = None
            st.session_state['compare_file_sig'] = None
            st.rerun()

@st.dialog("Operating Manual", width="large")
def show_manual_dialog():
    try:
        with open("manual.txt", "r", encoding="utf-8") as f:
            content = f.read()
        st.markdown(content)
    except Exception as e:
        st.error(f"Could not load manual: {e}")

# Main Layout
# Adjust ratio to give more space to controls on smaller screens
col_main, col_analysis = st.columns([4, 1])

with col_analysis:
    # Pipeline Header with Refresh Button
    # Use Equal columns to give button plenty of space
    c_pipe, c_refresh, c_extract, c_help = st.columns([1.5, 1, 1, 1])
    with c_pipe:
        st.markdown("#### Pipeline")
    with c_refresh:
        # Use use_container_width=True to make it wider (fill column)
        if st.button("⟳", help="Refresh", key="refresh_pipeline", use_container_width=True):
            with st.spinner("Refreshing..."):
                 run_pipeline()
            st.rerun()
    with c_extract:
        if st.button("⭳", help="Extract Excel", key="extract_excel_btn", use_container_width=True):
            extract_data_to_excel()
    with c_help:
        if st.button("❓", help="Open Manual", key="help_manual_btn", use_container_width=True):
            show_manual_dialog()
    
    with st.expander("Pre-processing"):
        st.session_state['pp_compression'] = st.number_input(
            "Compression (target N scans)", 
            min_value=1, 
            value=st.session_state['pp_compression'],
            step=1,
            on_change=run_pipeline,
            help="This step is used to reduce the size of the data file to speed up the analysis and also to increase the deconvolution process, which otherwise tends to overestimate the number of peaks in relatively large peaks. It is done by binning scans into a smaller number of scans. The binning factor is determined by the user, who sets a target number of scans. The software then calculates the binning factor required to achieve this target number of scans. CRITICAL: the binnign is conducted per ion (m/z) channel, not the TIC. This maintains the integruity of peaks, while reducing the file size."
        )
        
        c1, c2 = st.columns(2)
        with c1:
            st.session_state['pp_cutoff_start'] = st.number_input(
                "Cutoff start (min)", 
                min_value=0.0, 
                value=st.session_state['pp_cutoff_start'],
                step=0.1,
                on_change=run_pipeline,
                help="Optional. Use this to cut out parts of the chromatogram that are not relevant to the analysis. For example, if you are only interested in the volatile compounds, you can cut out the part of the chromatogram that contains the non-volatile compounds."
            )
        with c2:
            st.session_state['pp_cutoff_end'] = st.number_input(
                "Cutoff end (min)", 
                min_value=0.0, 
                value=st.session_state['pp_cutoff_end'],
                step=0.1,
                on_change=run_pipeline,
                help="Optional. Use this to cut out parts of the chromatogram that are not relevant to the analysis. For example, if you are only interested in the volatile compounds, you can cut out the part of the chromatogram that contains the non-volatile compounds."
            )
            
        st.session_state['pp_noise_window'] = st.number_input(
            "Electric noise reduction (window size in scans)", 
            min_value=1, 
            value=st.session_state['pp_noise_window'],
            step=1,
            on_change=run_pipeline,
            help="smoothes the curve by removing high frequency noise. It applies a polynomial smoothing algorithm (Savitzky-Golay). The user can set the window size. The larger the window size, the more smoothing is applied, but some peaks may lose their shape. Apply carefuly and keep the default if not sure"
        )
        
        st.session_state['pp_remove_contaminants'] = st.checkbox(
            "Remove common contaminants",
            value=st.session_state['pp_remove_contaminants'],
            on_change=run_pipeline,
            help="this step removes ions that are commonly found in GCMS analysis, but are not relevant to the analysis. These include 18 (water), 28 (nitrogen), 32 (oxygen), 40 (argon), 44 (carbon dioxide). Ion channels are completely removed from the dataset. This means that you won't see them in the chromatogram."
        )
        
        st.session_state['pp_bleed_peak_size'] = st.number_input(
            "Column bleed (peak size in scans)", 
            min_value=1, 
            value=st.session_state['pp_bleed_peak_size'],
            step=1,
            on_change=run_pipeline,
            help="This step corrects for the increased column bleed in temperature ramps. It is done by calculating a local minimum, assuming that this is the baseline. The baseline is then subtracted from the chromatogram within a certain window. The windo size is determined by the user and should be approximately the width of the peaks you are interested in in scans."
        )
        
        st.session_state['pp_spectral_cleaning'] = st.number_input(
            "Spectral cleaning cutoff (%)", 
            min_value=0.0, 
            max_value=100.0,
            value=st.session_state['pp_spectral_cleaning'],
            step=0.1,
            format="%.2f",
            on_change=run_pipeline,
            help="this step removes very minor ions from each scan. It is done by calculating the relative intensity of the ion in the scan and comparing each to a threshold determined by the user (in %). For example, if the threashold is set to 1, ions representing less than 1% of the total intensity in the scan are removed."
        )

        st.session_state['pp_show_original'] = st.checkbox(
            "Show original chromatogram",
            value=st.session_state['pp_show_original'],
            help="When on, draw the original chromatogram as loaded, before all processing (compression, cutoffs, noise reduction etc)."
        )

        
    with st.expander("Deconvolution"):
        st.number_input(
            "Baseline Threshold (Auto-Optimized)", 
            min_value=0.0, 
            step=100.0,
            key='deconv_baseline_threshold',
            on_change=run_pipeline,
            help="The absolute baseline intensity threshold used in topological segmentation and the SVD absolute variance check. Example: Raising this prevents the algorithm from attempting to split regions of pure baseline noise into features, thereby reducing false positives."
        )
        st.number_input(
            "Window Expansion (scans)", 
            min_value=1, 
            step=1,
            key='deconv_window_expansion',
            on_change=run_pipeline,
            help="Determines how much the Region of Interest (ROI) boundaries are padded (in scans) around detected peak regions before running MCR-ALS. Example: Increasing this value helps capture the full tailing of a peak, providing better spectral reconstruction, but could inadvertently merge adjacent peaks if set too large."
        )
        st.number_input(
            "Variance Threshold (%)", 
            min_value=0.1, 
            step=0.1,
            key='deconv_variance_threshold',
            on_change=run_pipeline,
            help="Sets the relative variance threshold for Singular Value Decomposition (SVD). It dictates what proportion of variance a component must explain to be considered a 'true' chemical signal rather than noise. Example: Lowering this value will lead to the detection of more of the smaller peaks, at the cost of incorrectly identifying noise as genuine peaks."
        )
        st.number_input(
            "Noise Offset (SIMPLISMA)", 
            min_value=0.1, 
            step=0.1,
            key='deconv_noise_offset',
            on_change=run_pipeline,
            help="Adds a small constant offset when calculating variable purity during the SIMPLISMA initial guess step. Example: Increasing this reduces the chance of selecting pure noise as a starting point for deconvolution, keeping the focus on actual peaks, but setting it too high might cause you to miss very small real peaks in a noisy background."
        )
        st.number_input(
            "Minimum Peak Area", 
            min_value=0.0, 
            step=10000.0,
            key='deconv_min_area',
            on_change=run_pipeline,
            help="The absolute minimum area threshold a deconvoluted peak's profile must meet to be retained in the final list. Example: Raising this value will aggressively filter out small, insignificant peaks from the final list, giving a cleaner summary of only your major constituents."
        )

    with st.expander("Identification"):
        if st.button("⌕", help="View library", key="id_view_lib", use_container_width=True):
            view_library_dialog(st.session_state.get('id_library_choice', "Global library"), theme)
                
        # Forward and Reverse scores on the same line
        c_fwd, c_rev = st.columns(2)
        with c_fwd:
            st.session_state['id_forward_score'] = st.number_input(
                "Forward",
                min_value=0,
                max_value=1000,
                value=st.session_state['id_forward_score'],
                step=10,
                help="Determines how similar the candidate's full experimental spectrum must be to the library spectrum based on a cosine similarity score (0-999). Example: Increasing this to 900 guarantees high overall spectral similarity but may miss compounds whose spectra are slightly distorted by co-eluting contaminants."
            )
        with c_rev:
             st.session_state['id_reverse_score'] = st.number_input(
                "Reverse",
                min_value=0,
                max_value=1000,
                value=st.session_state['id_reverse_score'],
                step=10,
                help="Determines spectral similarity based ONLY on the m/z peaks that are present in the library entry, ignoring any extra peaks found in your sample. Example: Setting this lower than the forward score allows the system to confidently match compounds even when the experimental peak is unavoidably contaminated by neighboring impurities."
            )

        st.session_state['id_column'] = st.selectbox(
            "Column",
            ["DB1-like", "DB5-like", "DBWax-like"],
            index=["DB1-like", "DB5-like", "DBWax-like"].index(st.session_state['id_column']),
            help="Selects the stationary phase column type (e.g., DB5-like). This ensures that retention indices generated from the sample can be correctly compared against the specific reference library values for that chemistry."
        )

        st.session_state['id_ri_penalty'] = st.selectbox(
            "RI Penalty",
            ["none", "light", "standard", "heavy"],
            index=["none", "light", "standard", "heavy"].index(st.session_state['id_ri_penalty']),
            help="Determines the strictness of the retention index tolerance window (\"None\", \"Light\", \"Standard\", \"Heavy\"). Example: Changing this to \"Heavy\" strictly enforces RI matching within a very tight window, reducing false compound identifications. However, it might reject correct matches if your chromatogram's RI calibration is slightly off."
        )

        st.session_state['id_exclude_by_kingdom'] = st.checkbox(
            "Exclude compounds not found in kingdom",
            value=st.session_state['id_exclude_by_kingdom'],
            help="Filters match candidates depending on their biological kingdom origin, if that metadata is provided in the library. Example: Selecting \"plant\" will remove potential synthetic or mammalian candidates from the matching pool, reducing unlikely false positives."
        )

        if st.session_state['id_exclude_by_kingdom']:
            st.session_state['id_kingdom'] = st.selectbox(
                "Kingdom",
                ["plant", "animal", "fungi", "bacteria/archaea"],
                index=["plant", "animal", "fungi", "bacteria/archaea"].index(st.session_state['id_kingdom']),
                help="Filters match candidates depending on their biological kingdom origin, if that metadata is provided in the library. Example: Selecting \"plant\" will remove potential synthetic or mammalian candidates from the matching pool, reducing unlikely false positives."
            )

    with st.expander("Batch analysis"):
        # Step 1: Load Alkane Standard (Optional)
        if st.button("1. Load Alkane Standard (Optional)", help="1. Load Alkane Standard (Optional)", key="btn_load_alkane", use_container_width=True):
            import subprocess, sys
            script = """import tkinter as tk
from tkinter import filedialog
root = tk.Tk()
root.withdraw()
root.attributes('-topmost', True)
p = filedialog.askopenfilename(title="Select Alkane Standard (CDF)", filetypes=[("MS files", "*.cdf;*.mzxml;*.mzml;*.xml;*.CDF;*.MZXML;*.MZML;*.XML")])
print(p)
"""
            try:
                std_path = subprocess.check_output([sys.executable, "-c", script], text=True).strip()
                if std_path:
                    st.session_state['batch_std_path'] = std_path
                    st.rerun()
            except Exception as e:
                st.error(f"Dialog error: {e}")
            
        if st.session_state.get('batch_std_path'):
            st.success(f"Standard loaded: {os.path.basename(st.session_state['batch_std_path'])}")
            
        # Step 2: Load CDF Samples (always available)
        if st.button("2. Load CDF Samples", help="2. Load CDF Samples", key="btn_load_samples", use_container_width=True):
            import subprocess, sys
            script = """import tkinter as tk
from tkinter import filedialog
root = tk.Tk()
root.withdraw()
root.attributes('-topmost', True)
p = filedialog.askopenfilenames(title="Select CDF Samples", filetypes=[("MS files", "*.cdf;*.mzxml;*.mzml;*.xml;*.CDF;*.MZXML;*.MZML;*.XML")])
print("|".join(p))
"""
            try:
                cdf_paths_str = subprocess.check_output([sys.executable, "-c", script], text=True).strip()
                if cdf_paths_str:
                    paths = [p for p in cdf_paths_str.split("|") if p.strip()]
                    if paths:
                        st.session_state['batch_cdf_paths'] = paths
                        st.rerun()
            except Exception as e:
                st.error(f"Dialog error: {e}")
                
        if st.session_state.get('batch_cdf_paths'):
            st.success(f"Samples loaded: {len(st.session_state['batch_cdf_paths'])}")
            
            # Step 3: Run Batch (available as long as samples are loaded)
            if st.button("3. Run Batch Analysis", help="3. Run Batch Analysis", key="btn_run_batch", use_container_width=True, type="primary"):
                run_batch_analysis(st.session_state.get('batch_std_path'), st.session_state['batch_cdf_paths'])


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
             
        # Parse Streamlit's automatic Plotly event state BEFORE rendering the chart
        # This completely eliminates double-rerun zoom drop race conditions.
        if "tic_chart" in st.session_state:
            tic_event = st.session_state["tic_chart"]
            if isinstance(tic_event, dict) and "selection" in tic_event and tic_event["selection"]["points"]:
                clicked_point = tic_event["selection"]["points"][0]
                clicked_rt = clicked_point["x"]
                idx = (np.abs(rt - clicked_rt)).argmin()
                if idx != st.session_state['selected_scan_idx']:
                     st.session_state['selected_scan_idx'] = int(idx)
                     
                     # Sync explicit ID from manual table click
                     if hasattr(loader, 'deconv_df') and not loader.deconv_df.empty:
                         # Threshold for RT match (e.g., 0.05 min)
                         diffs = np.abs(loader.deconv_df['RT'] / 60.0 - clicked_rt)
                         if diffs.min() <= 0.05:
                             matched_row_idx = int(diffs.argmin())
                             # Set our custom explicit selection state
                             st.session_state['explicit_comp_id'] = loader.deconv_df.iloc[matched_row_idx]['Peak_ID']
                         else:
                             st.session_state['explicit_comp_id'] = None
                            
                     st.session_state['last_clicked_rt'] = clicked_rt
                            
         # Listen for table clicks and update explicit_comp_id
        if "components_df" in st.session_state:
            comp_state = st.session_state["components_df"]
            if isinstance(comp_state, dict) and "selection" in comp_state and comp_state["selection"]["rows"]:
                display_row_idx = comp_state["selection"]["rows"][0]
                
                # Only update if the row selection changed manually (not just persisting across reruns)
                if display_row_idx != st.session_state.get('last_selected_row'):
                    st.session_state['last_selected_row'] = display_row_idx
                    if hasattr(loader, 'deconv_df') and not loader.deconv_df.empty:
                        mapping = st.session_state.get('df_viz_mapping', [])
                        if display_row_idx < len(mapping):
                            orig_idx = mapping[display_row_idx]
                            target_scan = int(loader.deconv_df.iloc[orig_idx]['Scan_Index'])
                            if target_scan != st.session_state['selected_scan_idx']:
                                 st.session_state['selected_scan_idx'] = target_scan
                                 
                            # Sync explicit ID from manual table click
                            st.session_state['explicit_comp_id'] = loader.deconv_df.iloc[orig_idx]['Peak_ID']
        
        # Split layout for TIC and Table - making TIC 70% and Table 30%
        col_tic, col_table = st.columns([7, 3])
        
        with col_tic:
            # --- Upper Section: TIC ---
            title_text = f"TIC - {st.session_state['file_name']}"
            if st.session_state['file_name_compare']:
                title_text += f" vs {st.session_state['file_name_compare']}"
                
            st.subheader(title_text)
            
            selected_comp_id = st.session_state.get('explicit_comp_id')
            selected_scan = st.session_state['selected_scan_idx']
            selected_rt = rt[selected_scan]
            
            if selected_comp_id:
                st.markdown(f"**🔴 Active Selection:** `{selected_comp_id}` at **{selected_rt:.2f} min**")
            else:
                st.markdown("**Click on a point in the chart below to select a scan.**")
                
            # --- Global Position Minimap ---
            if len(rt_display) > 0:
                fig_map = go.Figure()
                fig_map.add_trace(go.Scattergl(
                    x=rt_display[::10], # Downsample by 10 for performance
                    y=tic_display[::10],
                    mode='lines',
                    fill='tozeroy',
                    line=dict(color=theme['grid_color'], width=1),
                    fillcolor=theme['secondary_bg_color'],
                    hoverinfo='skip'
                ))
                
                # Highlight active peak context
                if selected_comp_id:
                    fig_map.add_vline(x=selected_rt, line_color='red', line_width=3)
                else:
                    fig_map.add_vline(x=selected_rt, line_color=theme['accent_color'], line_width=1)
                
                fig_map.update_layout(
                    height=50,
                    margin=dict(l=0, r=0, t=0, b=0),
                    paper_bgcolor=theme['bg_color'],
                    plot_bgcolor=theme['bg_color'],
                    xaxis=dict(visible=False, range=[rt_display[0], rt_display[-1]]),
                    yaxis=dict(visible=False),
                    showlegend=False,
                    dragmode=False
                )
                
                st.plotly_chart(fig_map, use_container_width=True, config={'displayModeBar': False})
    

        # Create interactive TIC plot
        fig_tic = go.Figure()
        
        # Original Primary Trace (if enabled)
        if st.session_state.get('pp_show_original', False):
            if hasattr(loader, 'original_retention_times') and hasattr(loader, 'original_tic'):
                orig_rt = loader.original_retention_times / 60.0
                orig_tic = loader.original_tic
                fig_tic.add_trace(go.Scattergl(
                    x=orig_rt,
                    y=orig_tic,
                    mode='lines',
                    name=st.session_state['file_name'] + ' (Original)',
                    line=dict(color='gray', width=1),
                    opacity=0.5,
                    hoverinfo='skip',
                    uid="primary_tic_original"
                ))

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
            
            # Original Secondary Trace (if enabled)
            if st.session_state.get('pp_show_original', False):
                if hasattr(loader_compare, 'original_retention_times') and hasattr(loader_compare, 'original_tic'):
                    orig_rt_c = loader_compare.original_retention_times / 60.0
                    orig_tic_c = loader_compare.original_tic
                    fig_tic.add_trace(go.Scattergl(
                        x=orig_rt_c,
                        y=orig_tic_c,
                        mode='lines',
                        name=st.session_state['file_name_compare'] + ' (Original)',
                        line=dict(color='gray', width=1),
                        opacity=0.3,
                        hoverinfo='skip',
                        uid="compare_tic_original"
                    ))

            fig_tic.add_trace(go.Scattergl(
                x=rt_c_display, 
                y=tic_c_display, 
                mode='lines', # No markers needed for secondary unless we want to click on it too
                name=st.session_state['file_name_compare'], 
                line=dict(color=theme['secondary_line'], width=1),
                hoverinfo='x+y',
                uid="compare_tic"
            ))
            
        # Add Auto-Baseline Threshold Line
        if st.session_state.get('deconv_baseline_threshold', 0.0) > 0:
            fig_tic.add_hline(
                y=st.session_state['deconv_baseline_threshold'], 
                line_dash="dash", 
                line_color="red", 
                exclude_empty_subplots=False,
                opacity=0.6,
                annotation_text="Baseline Noise Floor"
            )
    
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
        
        # Deconvolution Peaks
        if hasattr(loader, 'deconv_peaks') and loader.deconv_peaks:
            peak_rts = [p['RT'] / 60.0 for p in loader.deconv_peaks]
            peak_ints = [tic_display[min(p['Scan_Index'], len(tic_display)-1)] * 1.05 for p in loader.deconv_peaks]
            peak_texts = [p['Peak_ID'] for p in loader.deconv_peaks]
            
            # Define two distinct alternating colors matching the theme vibe
            color_a = 'rgba(0, 255, 255, 0.4)'   # Cyan-ish
            color_b = 'rgba(255, 0, 255, 0.4)'   # Magenta-ish
            
            drawn_peak_count = 0
            for i, p in enumerate(loader.deconv_peaks):
                nz_indices = np.where(p['Profile'] > 0)[0]
                if len(nz_indices) > 0:
                    start_idx = max(0, nz_indices[0] - 1)
                    end_idx = min(len(rt_display), nz_indices[-1] + 2)
                    
                    # Create the x and y arrays for this specific peak's profile
                    p_rt = rt_display[start_idx:end_idx]
                    p_prof = p['Profile'][start_idx:end_idx]
                    
                    # Alternate colors based ONLY on drawn peaks
                    fill_color = color_a if drawn_peak_count % 2 == 0 else color_b
                    
                    fig_tic.add_trace(go.Scattergl(
                        x=p_rt,
                        y=p_prof,
                        mode='lines',
                        fill='tozeroy',
                        name=p['Peak_ID'],
                        line=dict(color='rgba(0,0,0,0)', width=0),
                        fillcolor=fill_color,
                        hoverinfo='skip',
                        showlegend=False,
                        uid=f"deconv_peak_{i}"
                    ))
                    
                    drawn_peak_count += 1
            
            # Keep setup entirely static so Plotly maintains identical structure and natively locks the user's manual zoom
            fig_tic.add_trace(go.Scatter(
                x=peak_rts,
                y=peak_ints,
                mode='markers',
                marker=dict(symbol='triangle-down', size=10, color='rgba(255,255,255,0.8)', line=dict(color='black', width=1)), 
                name='Deconvoluted Peaks',
                hovertext=peak_texts,
                hoverinfo='text+x',
                uid="deconv_peaks_apex"
            ))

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
                uirevision=st.session_state.get('file_name', 'constant')
            ),
            yaxis=dict(
                title="Total Intensity (Avg)", 
                gridcolor=theme['grid_color'],
                zerolinecolor=theme['grid_color'],
                uirevision=st.session_state.get('file_name', 'constant')
            ),
            margin=dict(l=0, r=0, t=30, b=0),
            height=250,
            hovermode="x", 
            dragmode='zoom',
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            uirevision=st.session_state.get('file_name', 'constant'), # Preserves zoom on rerun reliably
        )
        
        col_tic.plotly_chart(
            fig_tic, 
            use_container_width=True,
            on_select="rerun",
            selection_mode="points",
            key="tic_chart",
            theme=None,
            config={'scrollZoom': True, 'displayModeBar': True, 'doubleClick': 'reset'}
        )
    
        
        # Calculate RI for current scan
        current_rt_val = rt[st.session_state['selected_scan_idx']]
        ri_val = None
        if st.session_state['ri_markers']:
             ri_val = calculate_retention_index(current_rt_val, st.session_state['ri_markers'])
    
        ri_text = f" | RI: {ri_val:.0f}" if ri_val is not None else ""
        col_tic.caption(f"Scan: {st.session_state['selected_scan_idx']} | RT: {current_rt_val:.2f} min{ri_text}")
            
        with col_table:
            # Add top margin to align with the chromatogram title
            st.markdown("<div style='margin-top: 2rem;'></div>", unsafe_allow_html=True)
            if hasattr(loader, 'deconv_df') and not loader.deconv_df.empty:
                n_components = len(loader.deconv_df)
                st.markdown(f"#### Identified Components ({n_components})")
                
                # Prepare dataframe for selection
                df_display = loader.deconv_df.copy()
                df_display['RT (min)'] = df_display['RT'] / 60.0
                
                # Inject RI calculation into both display table and peak dictionaries
                if st.session_state.get('ri_markers'):
                    df_display['RI'] = df_display['RT (min)'].apply(
                        lambda x: calculate_retention_index(x, st.session_state['ri_markers'])
                    )
                    # ALSO update the actual dictionaries so matcher.match_component() can find it!
                    for p in loader.deconv_peaks:
                        p['RI'] = calculate_retention_index(p['RT'] / 60.0, st.session_state['ri_markers'])
                else:
                    df_display['RI'] = np.nan
                    for p in loader.deconv_peaks:
                        p.pop('RI', None)
                    
                df_viz = df_display[['Peak_ID', 'RT (min)', 'RI']].copy()
                
                # Reorder so selected peak is at the top
                selected_comp_id = st.session_state.get('explicit_comp_id')
                if selected_comp_id:
                    df_viz['_orig_idx'] = df_viz.index
                    is_selected = df_viz['Peak_ID'] == selected_comp_id
                    if is_selected.any():
                        df_viz = pd.concat([df_viz[is_selected], df_viz[~is_selected]]).reset_index(drop=True)
                else:
                    df_viz['_orig_idx'] = df_viz.index
                
                # Save original indexing to map clicks back correctly
                st.session_state['df_viz_mapping'] = df_viz['_orig_idx'].tolist()
                df_viz = df_viz.drop(columns=['_orig_idx'])
                
                # Format using column_config to ensure hiding decimals as requested
                col_config = {
                    "Peak_ID": st.column_config.Column("Peak_ID", disabled=True),
                    "RT (min)": st.column_config.NumberColumn("RT (min)", format="%.2f", disabled=True),
                    "RI": st.column_config.NumberColumn("RI", format="%d", disabled=True),
                }

                # Pandas Styler for alternating row colors based on theme
                def highlight_rows(x):
                    df_colors = pd.DataFrame('', index=x.index, columns=x.columns)
                    # Use index position for alternating colors
                    bg_col = theme['bg_color']
                    blend_col = "rgba(100, 150, 255, 0.08)"
                    for i in range(len(x)):
                        if i % 2 == 0:
                            # Subtle bluish overlay for alternating rows
                            css = f"background-color: {bg_col}; background-image: linear-gradient({blend_col}, {blend_col}); color: {theme['text_color']}; border: none;"
                        else:
                            # Base
                            css = f"background-color: {bg_col}; color: {theme['text_color']}; border: none;"
                        df_colors.iloc[i] = css
                    return df_colors
                
                # Apply header styling
                header_props = [
                    ('background-color', theme['secondary_bg_color']),
                    ('color', theme['accent_color']),
                    ('font-weight', 'bold'),
                    ('font-size', '1.1em'),
                    ('border-bottom', f"2px solid {theme['accent_color']}")
                ]
                
                styled_df = df_viz.style.apply(highlight_rows, axis=None).set_table_styles([{'selector': 'th', 'props': header_props}, {'selector': 'td', 'props': [('border', 'none')]}])

                # Wrapped in a div for tighter constraint handling
                st.markdown("<div style='max-height: 400px; overflow-y: auto;'>", unsafe_allow_html=True)
                st.dataframe(
                    styled_df,
                    use_container_width=True,
                    height=250, # Set lower fixed height to avoid overlap
                    hide_index=True,
                    column_config=col_config,
                    key="components_df",
                    on_select="rerun",
                    selection_mode="single-row"
                )
                st.markdown("</div>", unsafe_allow_html=True)
            else:
                st.markdown("#### Identified Components")
                st.info("No components deconvoluted yet.")
        
        # --- Lower Section: Mass Spectrum ---
        current_scan_idx = st.session_state['selected_scan_idx']
        current_rt = rt[current_scan_idx]
        # Look for potential ID selection in session state FIRST to plot it in the main MS figure
        library_match_mz = None
        library_match_int = None
        library_match_name = None
        library_match_record = None
        active_comp_id = st.session_state.get('explicit_comp_id')
        matcher = st.session_state.get('library_matcher')
        
        # We need to recreate the matching logic briefly to find the matching row if one was selected
        if active_comp_id and matcher and hasattr(loader, 'deconv_peaks') and loader.deconv_peaks:
            comp_spectrum = None
            active_peak = None
            for peak in loader.deconv_peaks:
                if peak['Peak_ID'] == active_comp_id:
                    comp_spectrum = peak['Spectrum']
                    active_peak = peak
                    break
                    
            if comp_spectrum is not None:
                mask_s = loader.mz_axis >= 39.0
                comp_mz = loader.mz_axis[mask_s]
                comp_int = comp_spectrum[mask_s]
                
                if len(comp_mz) > 0 and np.max(comp_int) > 0:
                    results_df = matcher.match_component(
                        comp_mz, 
                        comp_int,
                        forward_threshold=st.session_state['id_forward_score'],
                        reverse_threshold=st.session_state['id_reverse_score'],
                        comp_ri=peak.get('RI', None),
                        id_column=st.session_state.get('id_column', 'DB5-like'),
                        ri_penalty=st.session_state.get('id_ri_penalty', 'standard')
                    )
                    
                    if not results_df.empty:
                        # Check session state for selection
                        pot_ids_state = st.session_state.get("potential_ids_df")
                        if isinstance(pot_ids_state, dict) and "selection" in pot_ids_state and pot_ids_state["selection"]["rows"]:
                            sel_idx = pot_ids_state["selection"]["rows"][0]
                            # Same index reconstruction as col_ids uses
                            display_cols = ['Name', 'Forward_Score', 'Reverse_Score', 'RI Verified']
                            if 'CASNO' in results_df.columns:
                                display_cols.insert(1, 'CASNO')
                            res_display = results_df[display_cols].copy()
                            res_display['_original_idx'] = res_display.index
                            res_display = res_display.reset_index(drop=True)
                            
                            try:
                                orig_idx = res_display.iloc[sel_idx]['_original_idx']
                                lib_record = results_df.loc[orig_idx]
                                lib_mz = lib_record.get('mz')
                                lib_int = lib_record.get('intensity')
                                if isinstance(lib_mz, np.ndarray) and len(lib_mz) > 0 and isinstance(lib_int, np.ndarray) and len(lib_int) > 0:
                                    library_match_mz = lib_mz
                                    library_match_int = lib_int
                                    library_match_name = lib_record.get('Name', 'Unknown')
                                    library_match_record = lib_record
                            except IndexError:
                                pass # In case selection goes out of bounds during rerun

        # Split layout for MS and Potential IDs Table
        if library_match_mz is not None:
            col_ms, col_hist, col_ids = st.columns([5, 2, 3])
        else:
            col_ms, col_ids = st.columns([7, 3])
            col_hist = None
        
        with col_ms:
            header_text = f"Mass Spectrum at {current_rt:.2f} min"
            if ri_val is not None:
                header_text += f"; RI = {ri_val:.0f}"
                
            st.subheader(header_text)
            fig_ms = go.Figure()
    
        # Function to Process and Add Trace
        def add_spectrum_trace(loader_obj, scan_idx, color, name, show_legend=True, flip=False):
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
                
                if flip:
                    y_vals = -rel_intensity_s
                    hovertext = [f"m/z: {m:.1f}<br>Rel: {r:.1f}%" for m, r in zip(mz_s, rel_intensity_s)]
                    text_y = y_vals
                    text_pos = 'bottom center'
                else:
                    y_vals = rel_intensity_s
                    hovertext = [f"m/z: {m:.1f}<br>Rel: {r:.1f}%" for m, r in zip(mz_s, y_vals)]
                    text_y = y_vals
                    text_pos = 'top center'
                
                # Spectrum
                fig_ms.add_trace(go.Bar(
                    x=mz_s, 
                    y=y_vals, 
                    name=name, 
                    marker_color=color,
                    width=0.4, 
                    opacity=0.6 if loader_compare else 1.0, # Transparency if overlaying
                    hovertext=hovertext,
                    showlegend=show_legend
                ))
                
                # Labels
                p_mz, p_int, p_lbl = find_major_peaks(mz_s, rel_intensity_s, threshold=1.0, distance=10.0)
                if p_mz:
                    # flip labels if needed
                    lbl_y = [-i for i in p_int] if flip else p_int
                    fig_ms.add_trace(go.Scatter(
                        x=p_mz,
                        y=lbl_y,
                        mode='text',
                        text=p_lbl,
                        textposition=text_pos,
                        textfont=dict(size=11, color=color),
                        hoverinfo='skip',
                        showlegend=False
                    ))
            except Exception as e:
                st.error(f"Error processing spectrum for {name}: {e}")
    
        # Add Primary Spectrum
        add_spectrum_trace(loader, current_scan_idx, theme['primary_line'], st.session_state['file_name'])
        
        # Add Deconvoluted Spectrum if the selected scan is a peak
        if hasattr(loader, 'deconv_peaks') and loader.deconv_peaks:
            for peak in loader.deconv_peaks:
                if peak['Scan_Index'] == current_scan_idx:
                    # Need to add peak['Spectrum'] trace manually since it's not in a loader obj
                    mask_s = loader.mz_axis >= 39.0
                    mz_s = loader.mz_axis[mask_s]
                    intensity_s = peak['Spectrum'][mask_s]
                    
                    if len(mz_s) > 0 and np.max(intensity_s) > 0:
                        rel_int_s = intensity_s / np.max(intensity_s) * 100
                        fig_ms.add_trace(go.Bar(
                            x=mz_s, 
                            y=rel_int_s, 
                            name=f"{peak['Peak_ID']} (Deconvoluted)", 
                            marker_color=theme['accent_color'],
                            width=0.4, 
                            opacity=0.6,
                            hovertext=[f"m/z: {m:.1f}<br>Rel: {r:.1f}%" for m, r in zip(mz_s, rel_int_s)]
                        ))
                    break # Only one max per scan index usually

        # Add Compare Spectrum (if exists)
        if loader_compare:
            # Find closest scan in secondary file based on RT
            rt_c, _ = loader_compare.get_tic()
            rt_c = rt_c / 60.0 # Convert to minutes first!
            idx_c = (np.abs(rt_c - current_rt)).argmin()
            
            add_spectrum_trace(loader_compare, int(idx_c), theme['secondary_line'], st.session_state['file_name_compare'])

        # Add Library Match Spectrum (Flipped downwards)
        if library_match_mz is not None and library_match_int is not None:
             rel_lib_int = (library_match_int / np.max(library_match_int)) * 100
             fig_ms.add_trace(go.Bar(
                x=library_match_mz,
                y=-rel_lib_int,
                name=f"Library ({library_match_name})",
                marker_color=theme['secondary_line'],
                width=0.4,
                opacity=0.8,
                hovertext=[f"Lib m/z: {m:.1f}<br>Rel: {r:.1f}%" for m, r in zip(library_match_mz, rel_lib_int)],
                showlegend=True
            ))
             
             p_mz, p_int, p_lbl = find_major_peaks(library_match_mz, rel_lib_int, threshold=1.0, distance=10.0)
             if p_mz:
                fig_ms.add_trace(go.Scatter(
                    x=p_mz,
                    y=[-i for i in p_int],
                    mode='text',
                    text=p_lbl,
                    textposition='bottom center',
                    textfont=dict(size=11, color=theme['secondary_line']),
                    hoverinfo='skip',
                    showlegend=False
                ))

        with col_ms:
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
                    range=[-120 if library_match_mz is not None else 0, 120],
                    tickvals=[-100, -50, 0, 50, 100],
                    ticktext=["100", "50", "0", "50", "100"] if library_match_mz is not None else None,
                    gridcolor=theme['grid_color'],
                    zerolinecolor=theme['grid_color']
                ),
                margin=dict(l=0, r=0, t=30, b=0),
                height=250,
                bargap=0,
                barmode='overlay', # Overlay bars
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            
            if library_match_mz is not None:
                 fig_ms.add_hline(y=0, line_color=theme['grid_color'], line_width=1)
            
            st.plotly_chart(fig_ms, use_container_width=True, key="ms_chart")

        if col_hist is not None:
            with col_hist:
                st.markdown("<div style='margin-top: 2rem;'></div>", unsafe_allow_html=True)
                st.markdown("#### RI Distribution")
                if library_match_record is not None and active_peak is not None:
                    # get RI list for the matched library compound
                    id_col = st.session_state.get('id_column', 'DB5-like')
                    ri_list = library_match_record.get(id_col, [])
                    if isinstance(ri_list, list) and len(ri_list) > 0:
                        valid_ris = [float(x) for x in ri_list if pd.notna(x)]
                        if valid_ris:
                            fig_hist = go.Figure()
                            fig_hist.add_trace(go.Histogram(
                                x=valid_ris,
                                nbinsx=15,
                                marker_color=theme['accent_color'],
                                opacity=0.7,
                                showlegend=False
                            ))
                            
                            # Sample compound RI
                            comp_ri_val = active_peak.get('RI', None)
                            if comp_ri_val is not None:
                                fig_hist.add_vline(x=comp_ri_val, line_dash="dash", line_color="red", line_width=2,
                                                   annotation_text="Sample", annotation_position="top right")
                            
                            fig_hist.update_layout(
                                paper_bgcolor=theme['paper_bg'],
                                plot_bgcolor=theme['plot_bg'],
                                font=dict(color=theme['text_color']),
                                xaxis=dict(title=f"RI ({id_col})", gridcolor=theme['grid_color']),
                                yaxis=dict(title="Count", gridcolor=theme['grid_color']),
                                margin=dict(l=0, r=0, t=10, b=0),
                                height=250
                            )
                            st.plotly_chart(fig_hist, use_container_width=True, key="hist_chart")
                        else:
                            st.info("No valid RI data.")
                    else:
                        st.info("No RI data for this compound.")
                else:
                    st.info("Select a potential ID.")

        with col_ids:
            st.markdown("<div style='margin-top: 2rem;'></div>", unsafe_allow_html=True)
            st.markdown("#### Potential IDs")
            
            # Use explicit_comp_id instead of just selected_comp_id from the table state
            # active_comp_id and matcher already extracted above
            if active_comp_id and matcher and hasattr(loader, 'deconv_peaks') and loader.deconv_peaks:
                # Find the spectrum for the selected component
                # We already did this above, but need to re-fetch the dataframe purely for display
                # We can reuse the same match call
                comp_spectrum = None
                for peak in loader.deconv_peaks:
                    if peak['Peak_ID'] == active_comp_id:
                        comp_spectrum = peak['Spectrum']
                        break
                        
                if comp_spectrum is not None:
                    mask_s = loader.mz_axis >= 39.0
                    comp_mz = loader.mz_axis[mask_s]
                    comp_int = comp_spectrum[mask_s]
                    
                    if len(comp_mz) > 0 and np.max(comp_int) > 0:
                        results_df = matcher.match_component(
                            comp_mz, 
                            comp_int,
                            forward_threshold=st.session_state['id_forward_score'],
                            reverse_threshold=st.session_state['id_reverse_score'],
                            comp_ri=peak.get('RI', None),
                            id_column=st.session_state.get('id_column', 'DB5-like'),
                            ri_penalty=st.session_state.get('id_ri_penalty', 'standard')
                        )
                        
                        if not results_df.empty:
                            # Select relevant columns to display
                            display_cols = ['Name', 'Forward_Score', 'Reverse_Score', 'RI Verified']
                            if 'CASNO' in results_df.columns:
                                display_cols.insert(1, 'CASNO')
                                
                            # Keep track of original index to fetch the full row later
                            res_display = results_df[display_cols].copy()
                            res_display['_original_idx'] = res_display.index
                            res_display = res_display.reset_index(drop=True)
                            
                            st.markdown("<div style='max-height: 250px; overflow-y: auto;'>", unsafe_allow_html=True)
                            
                            # Hide the _original_idx column from the UI
                            column_config = {
                                "_original_idx": None
                            }
                            
                            event_ids = st.dataframe(
                                res_display,
                                on_select="rerun",
                                selection_mode="single-row",
                                use_container_width=True,
                                height=250,
                                hide_index=True,
                                column_config=column_config,
                                key="potential_ids_df"
                            )
                            st.markdown("</div>", unsafe_allow_html=True)
                        else:
                            st.info("No matches found above thresholds.")
                    else:
                        st.info("Invalid spectrum for component.")
            else:
                if not active_comp_id:
                    st.info("Select a component to view potential IDs.")
                elif not matcher:
                    st.warning("Library matcher not loaded. Check library settings.")

    else:
        st.info("Please upload a CDF file to begin.")


