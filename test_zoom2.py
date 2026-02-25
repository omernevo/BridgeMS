import streamlit as st
import plotly.graph_objects as go
import numpy as np

st.set_page_config(layout="wide")
st.title("Zoom Test 2")

if "selected" not in st.session_state:
    st.session_state.selected = None

x = np.linspace(0, 10, 1000)
y = np.sin(x) + np.random.normal(0, 0.1, 1000)

fig = go.Figure()

fig.add_trace(go.Scatter(x=x, y=y, mode='lines', name='Data', uid='data'))

selection = st.session_state.get("plot_selection2", {})
if isinstance(selection, dict) and "selection" in selection and selection["selection"]["points"]:
    clicked_x = selection["selection"]["points"][0]["x"]
    st.session_state.selected = clicked_x

clicked_x = st.session_state.selected

hl_y = np.zeros(len(x))
hl_name = "Selected Component"
best_peak = clicked_x is not None

fig.add_trace(go.Scatter(
    x=x, y=hl_y, mode='lines', fill='tozeroy', name=hl_name, uid='highlight',
    hoverinfo='text',
    line=dict(color='rgba(0,0,0,0)')
))

fig.update_layout(
    uirevision='constant_string',
    xaxis=dict(uirevision='constant_string'),
    yaxis=dict(uirevision='constant_string'),
)

st.plotly_chart(fig, on_select="rerun", key="plot_selection2")
