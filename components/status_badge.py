import streamlit as st

def render_status_badge(evidence_status: str, safety_status: str):
    """Renders a modern glassmorphism badge based on evidence and safety status."""
    if safety_status and safety_status.startswith("Refused"):
        color = "#F87171"
        bg_color = "rgba(239, 68, 68, 0.12)"
        border = "rgba(239, 68, 68, 0.3)"
        dot_color = "#EF4444"
        icon = "⚠️"
        display_text = "Refused / Safety Blocked"
    elif evidence_status == "Strong Evidence":
        color = "#2DD4BF"
        bg_color = "rgba(45, 212, 191, 0.12)"
        border = "rgba(45, 212, 191, 0.3)"
        dot_color = "#14B8A6"
        icon = "✅"
        display_text = "Strong Evidence"
    elif evidence_status == "Moderate Evidence":
        color = "#FBBF24"
        bg_color = "rgba(251, 191, 36, 0.12)"
        border = "rgba(251, 191, 36, 0.3)"
        dot_color = "#F59E0B"
        icon = "ℹ️"
        display_text = "Moderate Evidence"
    elif evidence_status == "Limited Evidence":
        color = "#FB923C"
        bg_color = "rgba(251, 146, 60, 0.12)"
        border = "rgba(251, 146, 60, 0.3)"
        dot_color = "#F97316"
        icon = "⚠️"
        display_text = "Limited Evidence"
    else:
        # Insufficient Evidence or unknown
        color = "#F87171"
        bg_color = "rgba(239, 68, 68, 0.12)"
        border = "rgba(239, 68, 68, 0.3)"
        dot_color = "#EF4444"
        icon = "❌"
        display_text = "Insufficient Evidence"
        
    st.markdown(f"""
        <div style="margin-bottom: 1.5rem; margin-top: 0.75rem;">
            <div style="
                display: inline-flex; 
                align-items: center; 
                gap: 0.6rem;
                background-color: {bg_color}; 
                border: 1px solid {border}; 
                padding: 0.45rem 1.15rem; 
                border-radius: 9999px;
                color: {color};
                font-weight: 600;
                font-size: 0.9rem;
                backdrop-filter: blur(10px);
                box-shadow: 0 4px 15px -3px rgba(0,0,0,0.3);
            ">
                <span style="width: 8px; height: 8px; background-color: {dot_color}; border-radius: 50%; display: inline-block;"></span>
                <span>{icon} {display_text}</span>
            </div>
            <p style="color: var(--text-muted); font-size: 0.78rem; margin-top: 0.45rem; margin-left: 0.25rem; font-style: italic;">
                Evidence status reflects retrieval coverage and verification against canonical stroke guidelines.
            </p>
        </div>
    """, unsafe_allow_html=True)
