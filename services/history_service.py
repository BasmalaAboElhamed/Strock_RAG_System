import streamlit as st
import datetime
from typing import Dict, Any, List, Optional

def init_history():
    if "assessment_history" not in st.session_state:
        st.session_state.assessment_history = []

def save_assessment(question: str, result: Dict[str, Any]):
    init_history()
    entry = {
        "id": f"hist_{int(datetime.datetime.now().timestamp())}_{len(st.session_state.assessment_history)}",
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "question": question,
        "result": result
    }
    st.session_state.assessment_history.insert(0, entry)

def get_history() -> List[Dict[str, Any]]:
    init_history()
    return st.session_state.assessment_history
