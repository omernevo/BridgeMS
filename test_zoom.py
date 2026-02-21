import streamlit as st
import plotly.graph_objects as go
import numpy as np

if 'sel' not in st.session_state:
    st.session_state.sel = 0

x = np.arange(1000)
y = np.sin(x/50.0)

fig = go.Figure()
fig.add_trace(go.Scattergl(x=x, y=y, mode='lines', name='Line'))

# Add static markers
fig.add_trace(go.Scattergl(
    x=x[::100], 
    y=y[::100], 
    mode='markers', 
    marker=dict(color='green', size=10),
    uid="static_markers"
))

# Highlight mechanism
hl_x = [x[st.session_state.sel * 100]] if st.session_state.sel < 10 else [None]
hl_y = [y[st.session_state.sel * 100]] if st.session_state.sel < 10 else [None]

fig.add_trace(go.Scattergl(
    x=hl_x,
    y=hl_y,
    mode='markers',
    marker=dict(color='magenta', size=20),
    uid="hl_marker"
))

fig.update_layout(
    uirevision='constant',
    xaxis=dict(uirevision='constant'),
    yaxis=dict(uirevision='constant')
)

event = st.plotly_chart(fig, on_select="rerun", key="test_chart")

if event and event.selection.points:
    st.session_state.sel = int(event.selection.points[0]['pointIndex'])
    st.rerun()

st.write(f"Selected index: {st.session_state.sel}")
