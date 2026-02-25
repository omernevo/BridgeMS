import streamlit as st
import plotly.graph_objects as go
import numpy as np

st.set_page_config(layout="wide")
st.title("Zoom Test 5: The Streamlit Event Loop")
st.write("Does the selection event payload itself trigger the reset when read into state?")

x = np.linspace(0, 50, 500)
y = np.sin(x)

if "sel_x" not in st.session_state:
    st.session_state.sel_x = None

# Streamlit creates a dict for on_select 
selection_data = st.session_state.get("plot5_selection")

# Isolate whether just *reading* the click and forcing a rerun breaks it
if selection_data and "selection" in selection_data and selection_data["selection"]["points"]:
    st.session_state.sel_x = selection_data["selection"]["points"][0]["x"]

st.write(f"V5 Selected X: {st.session_state.sel_x}")

fig = go.Figure()

# Base
fig.add_trace(go.Scatter(
    x=x, y=y,
    mode='lines',
    name='Data Line'
))

# Highlight
# ONLY mutate the Y array values, never structural elements like lengths or properties
hl_y = np.zeros(len(x))
if st.session_state.sel_x is not None:
    idx = np.abs(x - st.session_state.sel_x).argmin()
    start = max(0, idx - 10)
    end = min(len(x), idx + 10)
    hl_y[start:end] = y[start:end]

fig.add_trace(go.Scatter(
    x=x, y=hl_y,
    mode='lines',
    fill='tozeroy',
    name='Highlight',
    fillcolor='rgba(255, 0, 0, 0.5)',
    line=dict(color='rgba(0,0,0,0)', width=0)
))

fig.update_layout(
    uirevision='const',
    xaxis=dict(uirevision='const'),
    yaxis=dict(uirevision='const')
)

# Streamlit Plotly Chart
st.plotly_chart(
    fig, 
    on_select="rerun", 
    key="plot5_selection",
    theme=None
)
