import streamlit as st
import time

if 'records' not in st.session_state:
    st.session_state['records'] = []

@st.dialog("My Dialog")
def my_dialog():
    st.write(f"Current records: {len(st.session_state['records'])}")
    
    if st.button("Append 10"):
        st.session_state['records'].extend(range(10))
        st.success("Appended 10 records!")
        time.sleep(1)
        st.rerun()

if st.button("Open Dialog"):
    my_dialog()
