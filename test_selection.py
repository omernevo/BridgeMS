import streamlit as st
import pandas as pd

st.title("Test Dataframe Selection")

df = pd.DataFrame({
    'Name': ['A', 'B', 'C'],
    'Score': [100, 90, 80]
})

st.write("Original DF:")
st.write(df)

event = st.dataframe(
    df, 
    on_select="rerun", 
    selection_mode="single-row"
)

st.write("Event Output:")
st.write(event)
