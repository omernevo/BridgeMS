import streamlit as st
import plotly.graph_objects as go
import numpy as np

st.set_page_config(layout="wide")
st.title("Zoom Test 6: Scalar Mutation Only")

x = np.linspace(0, 50, 500)
y = np.sin(x)

if "sel_x" not in st.session_state:
    st.session_state.sel_x = None

def on_click():
    event = st.session_state.get("plot6_selection", {})
    if "selection" in event and event["selection"]["points"]:
        st.session_state.sel_x = event["selection"]["points"][0]["x"]

# Base Data
fig = go.Figure()
fig.add_trace(go.Scatter(x=x, y=y, mode='lines', name='Data Line', uid='trace_base'))

# Single Point Marker Trace
m_x = [0]
m_y = [0]
m_color = 'rgba(0,0,0,0)'
if st.session_state.sel_x is not None:
    m_x = [st.session_state.sel_x]
    m_y = [np.sin(st.session_state.sel_x)]
    m_color = '#FF00FF'

fig.add_trace(go.Scatter(
    x=m_x, y=m_y, 
    mode='markers', 
    marker=dict(size=15, color=m_color),
    uid='trace_marker'
))

# Highlight Fill Trace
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
    line=dict(color='rgba(0,0,0,0)'),
    fillcolor='rgba(255, 0, 0, 0.5)',
    uid='trace_fill'
))

fig.update_layout(uirevision='constant', xaxis_uirevision='constant', yaxis_uirevision='constant')

st.plotly_chart(fig, on_select=on_click, selection_mode=["points"], theme=None, key="plot6_selection")
