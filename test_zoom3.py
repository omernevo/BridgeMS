import streamlit as st
import plotly.graph_objects as go
import numpy as np

st.set_page_config(layout="wide")
st.title("Zoom Test 3 (Deterministic)")

if "selected" not in st.session_state:
    st.session_state.selected = None

x = np.linspace(0, 10, 1000)
# Static y!
y = np.sin(x) 

fig = go.Figure()

fig.add_trace(go.Scatter(x=x, y=y, mode='lines', name='Data', uid='data'))

# Fake peaks
peak_x = [2.0, 5.0, 8.0]
peak_y = [np.sin(2.0), np.sin(5.0), np.sin(8.0)]

selection = st.session_state.get("plot_selection3", {})
if isinstance(selection, dict) and "selection" in selection and selection["selection"]["points"]:
    clicked_x = selection["selection"]["points"][0]["x"]
    st.session_state.selected = clicked_x

clicked_x = st.session_state.selected

hl_y = np.zeros(len(x))
hl_name = "Selected Component"
hl_hover = [""] * len(x)

best_peak = False
marker_colors = ['green', 'green', 'green']

if clicked_x is not None:
    # Find closest point
    idx = np.abs(x - clicked_x).argmin()
    start = max(0, idx - 25)
    end = min(len(x), idx + 25)
    hl_y[start:end] = y[start:end]
    for i in range(start, end):
        hl_hover[i] = "Highlighted!"
        
    # highlight nearest peak
    pidx = np.abs(np.array(peak_x) - clicked_x).argmin()
    if abs(peak_x[pidx] - clicked_x) < 1.0:
        marker_colors[pidx] = '#FF00FF'

# Base Peaks trace mimicking app.py
fig.add_trace(go.Scattergl(
    x=peak_x,
    y=peak_y,
    mode='markers',
    marker=dict(symbol='triangle-down', size=15, color=marker_colors, line=dict(color='black', width=1)), 
    name='Deconvoluted Peaks',
    uid="deconv_peaks_base"
))

fig.add_trace(go.Scatter(
    x=x, y=hl_y, mode='lines', fill='tozeroy', name=hl_name, uid='highlight',
    hoverinfo='text',
    hovertext=hl_hover,
    line=dict(color='rgba(0,0,0,0)'),
    fillcolor='rgba(255, 0, 255, 0.3)'
))

fig.update_layout(
    uirevision='constant_string',
    xaxis=dict(uirevision='constant_string', title="X-axis"),
    yaxis=dict(uirevision='constant_string', title="Y-axis"),
)

st.plotly_chart(fig, on_select="rerun", key="plot_selection3")
