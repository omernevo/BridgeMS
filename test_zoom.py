import streamlit as st
import plotly.graph_objects as go
import numpy as np

# A simple Streamlit app to test Plotly zoom reset
st.set_page_config(layout="wide")
st.title("Zoom Test")

if "selected" not in st.session_state:
    st.session_state.selected = None

# Dummy data
x = np.linspace(0, 10, 1000)
y = np.sin(x) + np.random.normal(0, 0.1, 1000)

fig = go.Figure()

# Base trace
fig.add_trace(go.Scatter(x=x, y=y, mode='lines', name='Data', uid='data'))

# Check current selection from session state
selection = st.session_state.get("plot_selection", {})

if isinstance(selection, dict) and "selection" in selection and selection["selection"]["points"]:
    clicked_x = selection["selection"]["points"][0]["x"]
    st.session_state.selected = clicked_x

clicked_x = st.session_state.selected

# Highlight trace
hl_y = np.zeros(len(x))
hl_name = "Selected (None)"
if clicked_x is not None:
    # Find closest 50 points
    idx = np.abs(x - clicked_x).argmin()
    start = max(0, idx - 25)
    end = min(len(x), idx + 25)
    hl_y[start:end] = y[start:end]
    hl_name = f"Selected ({clicked_x:.2f})"

fig.add_trace(go.Scatter(
    x=x, y=hl_y, mode='lines', fill='tozeroy', name=hl_name, uid='highlight',
    line=dict(color='rgba(0,0,0,0)')
))

fig.update_layout(
    uirevision='constant_string',
    xaxis=dict(uirevision='constant_string'),
    yaxis=dict(uirevision='constant_string'),
)

st.plotly_chart(fig, on_select="rerun", key="plot_selection")
