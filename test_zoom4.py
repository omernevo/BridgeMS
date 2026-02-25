import streamlit as st
import plotly.graph_objects as go
import numpy as np

st.set_page_config(layout="wide")
st.title("Zoom Test 4: Extreme Isolation")

# Hardcoded data so nothing changes length or identity
x = np.linspace(0, 50, 500)
y = np.sin(x)

# Session state to track selection
if "selected_x" not in st.session_state:
    st.session_state.selected_x = None

# Handle selection from the chart
selection_data = st.session_state.get("plot_selection4")
if selection_data and "selection" in selection_data and selection_data["selection"]["points"]:
    st.session_state.selected_x = selection_data["selection"]["points"][0]["x"]

# Build figure
fig = go.Figure()

# 1. Base Trace
fig.add_trace(go.Scatter(
    x=x, y=y,
    mode='lines',
    name='Data Line',
    uid='base_trace'
))

# 2. Highlight Polygon Trace
hl_y = [None] * len(x)
if st.session_state.selected_x is not None:
    # If clicked, show a small bump
    idx = np.abs(x - st.session_state.selected_x).argmin()
    start = max(0, idx - 10)
    end = min(len(x), idx + 10)
    for i in range(start, end):
        hl_y[i] = y[i]

fig.add_trace(go.Scatter(
    x=x, y=hl_y,
    mode='lines',
    fill='tozeroy',
    name='Highlight Box',
    line=dict(width=0), 
    fillcolor='rgba(255, 0, 255, 0.5)',
    uid='highlight_trace'
))

# Constant uirevision
fig.update_layout(
    uirevision='constant_string',
    xaxis=dict(uirevision='constant_string'),
    yaxis=dict(uirevision='constant_string')
)

st.plotly_chart(
    fig, 
    on_select="rerun", 
    key="plot_selection4",
    theme=None
)
