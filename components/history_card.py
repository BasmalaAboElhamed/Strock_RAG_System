import streamlit as st
from typing import Dict, Any, List, Optional
from services.history_service import get_history
from components.result_card import render_result


def render_history():
    # Show detail view if a history item is selected
    if st.session_state.get("selected_history_item"):
        render_assessment_details(st.session_state.selected_history_item)
        return
        
    st.markdown("""
        <div style="margin-bottom: 2rem;">
            <h1 style="
                margin: 0 0 0.5rem 0;
                font-size: 2.3rem;
                font-weight: 800;
                background: linear-gradient(135deg, #FFFFFF 40%, #93C5FD 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
            ">Assessment History</h1>
            <p style="color: var(--text-muted); font-size: 1.05rem; margin: 0;">
                Review past clinical inquiries and their verified evidence-grounded recommendations.
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    history = get_history()
    
    if not history:
        st.info("No assessments recorded yet. Conduct an assessment to build your inquiry log.")
        return
        
    # Filters and Sorting
    col1, col2 = st.columns([2, 1])
    with col1:
        filter_status = st.selectbox("Filter by Evidence Status", ["All", "Strong Evidence", "Moderate Evidence", "Limited Evidence", "Insufficient Evidence"])
    with col2:
        sort_order = st.selectbox("Sort Order", ["Newest First", "Oldest First"])
        
    filtered_history = history
    if filter_status != "All":
        filtered_history = [h for h in history if h["result"].get("evidence_status", "Insufficient Evidence") == filter_status]
        
    if sort_order == "Oldest First":
        filtered_history = list(reversed(filtered_history))
        
    if not filtered_history:
        st.warning("No assessments match the selected filter.")
        return
        
    # List History Cards
    for item in filtered_history:
        question = item["question"]
        timestamp = item["timestamp"]
        result = item["result"]
        evidence_status = result.get("evidence_status", "Insufficient Evidence")
        safety_status = result.get("safety_status", "")
        
        # Get a short preview
        preview = result.get("clinical_summary", "")
        if not preview and (evidence_status == "Insufficient Evidence" or safety_status.startswith("Refused")):
            preview = "VeriStroke could not retrieve sufficient evidence for this query, or the query was refused by guardrails."
            
        if len(preview) > 160:
            preview = preview[:157] + "..."
            
        # Determine badge styling for the preview card
        if safety_status.startswith("Refused") or evidence_status == "Insufficient Evidence":
            badge_color = "#F87171"
            badge_bg = "rgba(239, 68, 68, 0.12)"
            badge_border = "rgba(239, 68, 68, 0.3)"
        elif evidence_status == "Strong Evidence":
            badge_color = "#2DD4BF"
            badge_bg = "rgba(45, 212, 191, 0.12)"
            badge_border = "rgba(45, 212, 191, 0.3)"
        elif evidence_status == "Moderate Evidence":
            badge_color = "#FBBF24"
            badge_bg = "rgba(251, 191, 36, 0.12)"
            badge_border = "rgba(251, 191, 36, 0.3)"
        else:
            badge_color = "#FB923C"
            badge_bg = "rgba(251, 146, 60, 0.12)"
            badge_border = "rgba(251, 146, 60, 0.3)"
            
        st.markdown(f"""
            <div style="
                background: rgba(13, 23, 38, 0.7);
                backdrop-filter: blur(14px);
                border: 1px solid var(--border-subtle);
                padding: 1.4rem 1.6rem;
                border-radius: 14px;
                margin-bottom: 1.25rem;
                box-shadow: 0 4px 20px -5px rgba(0,0,0,0.4);
                transition: all 0.25s ease;
            ">
                <div style="display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem; margin-bottom: 0.6rem;">
                    <div style="font-weight: 600; font-size: 1.15rem; color: #FFFFFF; line-height: 1.4;">{question}</div>
                    <div style="color: var(--text-dim); font-size: 0.8rem; font-family: monospace; white-space: nowrap;">{timestamp}</div>
                </div>
                <div style="margin-bottom: 0.75rem;">
                    <span style="
                        display: inline-block;
                        background: {badge_bg};
                        border: 1px solid {badge_border};
                        color: {badge_color};
                        font-size: 0.75rem;
                        font-weight: 700;
                        padding: 0.2rem 0.65rem;
                        border-radius: 9999px;
                        text-transform: uppercase;
                        letter-spacing: 0.04em;
                    ">{evidence_status}</span>
                </div>
                <p style="color: var(--text-muted); font-size: 0.92rem; margin-bottom: 0.75rem; line-height: 1.55;">{preview}</p>
        """, unsafe_allow_html=True)
        
        if st.button("Inspect Clinical Assessment →", key=f"view_{item['id']}"):
            st.session_state.selected_history_item = item
            st.rerun()
            
        st.markdown("</div>", unsafe_allow_html=True)

def render_assessment_details(item: Dict[str, Any]):
    if st.button("← Back to History List"):
        st.session_state.selected_history_item = None
        st.rerun()
        
    st.markdown(f"""
        <div style="margin-top: 1rem; margin-bottom: 0.5rem; display: flex; align-items: center; gap: 0.5rem;">
            <span style="color: var(--text-dim); font-size: 0.85rem;">Timestamp:</span>
            <span style="color: var(--primary-cyan); font-size: 0.85rem; font-family: monospace;">{item['timestamp']}</span>
        </div>
    """, unsafe_allow_html=True)
    
    render_result(item["question"], item["result"])
