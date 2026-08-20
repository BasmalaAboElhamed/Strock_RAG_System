import streamlit as st

# Set page config FIRST
st.set_page_config(
    page_title="VeriStroke | Clinical AI",
    page_icon="⚕️",
    layout="wide",
    initial_sidebar_state="expanded"
)

from styles.theme import apply_theme
from components.sidebar import render_sidebar
from components.question_input import render_new_assessment
from services.pipeline_service import get_pipeline

def main():
    apply_theme()
    
    # Initialize pipeline in background (cached)
    try:
        get_pipeline()
    except Exception as e:
        st.error(f"Failed to load pipeline: {e}")
        return

    # Render global sidebar
    render_sidebar()
    
    # Page routing based on session state
    current_page = st.session_state.get('current_page', 'New Assessment')
    
    if current_page == "New Assessment":
        render_new_assessment()
    elif current_page == "History":
        from components.history_card import render_history
        render_history()
    elif current_page == "About VeriStroke":
        st.markdown("""
            <div style="margin-bottom: 2rem;">
                <h1 style="
                    margin: 0 0 0.5rem 0;
                    font-size: 2.3rem;
                    font-weight: 800;
                    background: linear-gradient(135deg, #FFFFFF 40%, #93C5FD 100%);
                    -webkit-background-clip: text;
                    -webkit-text-fill-color: transparent;
                ">About VeriStroke</h1>
                <p style="color: var(--text-muted); font-size: 1.05rem; line-height: 1.6; max-width: 800px; margin: 0;">
                    VeriStroke is an evidence-grounded clinical decision support tool designed to assist healthcare professionals by answering stroke-related medical questions using a strictly curated, traceable knowledge base.
                </p>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
            <div style="
                background: linear-gradient(135deg, rgba(245, 158, 11, 0.08) 0%, rgba(13, 23, 38, 0.7) 100%);
                border: 1px solid rgba(245, 158, 11, 0.25);
                border-left: 4px solid #F59E0B;
                padding: 1.25rem 1.6rem;
                border-radius: 14px;
                margin-bottom: 2.25rem;
                backdrop-filter: blur(14px);
            ">
                <h4 style="color: #FBBF24; margin: 0 0 0.35rem 0; font-size: 1.05rem; font-weight: 700;">Clinical Prototype Disclaimer</h4>
                <p style="margin: 0; font-size: 0.94rem; color: #E2E8F0; line-height: 1.55;">
                    VeriStroke is a prototype for clinical research and evaluation purposes. It is <strong>not a substitute for professional medical judgment, diagnosis, or treatment</strong>. Always consult official clinical guidelines and institutional protocols.
                </p>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
            <div style="display: flex; align-items: center; gap: 0.5rem; margin-bottom: 1.25rem;">
                <span style="font-size: 1.2rem;">📚</span>
                <h3 style="
                    margin: 0;
                    font-size: 1.35rem;
                    font-weight: 700;
                    background: linear-gradient(135deg, #FFFFFF 40%, #38BDF8 100%);
                    -webkit-background-clip: text;
                    -webkit-text-fill-color: transparent;
                ">Knowledge Base Sources</h3>
            </div>
        """, unsafe_allow_html=True)
        
        try:
            import json
            import os
            base_dir = os.path.dirname(__file__)
            registry_path = os.path.join(base_dir, "data", "metadata", "source_registry.json")
            with open(registry_path, "r", encoding="utf-8") as f:
                registry = json.load(f)
                sources = registry.get("sources", [])
                
            if sources:
                for src in sources:
                    st.markdown(f"""
                        <div style="
                            background: rgba(13, 23, 38, 0.65);
                            backdrop-filter: blur(14px);
                            border: 1px solid var(--border-subtle);
                            padding: 1.25rem 1.6rem;
                            border-radius: 14px;
                            margin-bottom: 1rem;
                            box-shadow: 0 4px 15px -4px rgba(0,0,0,0.3);
                        ">
                            <h4 style="margin: 0 0 0.35rem 0; color: #38BDF8; font-size: 1.05rem; font-weight: 600;">{src.get('document_name')}</h4>
                            <p style="color: var(--text-dim); font-size: 0.82rem; margin: 0 0 0.5rem 0;">{src.get('source_organization', 'Unknown Org')} • {src.get('publication_year', 'Unknown Year')}</p>
                            <p style="font-size: 0.92rem; color: #E2E8F0; margin: 0; line-height: 1.5;">{src.get('notes', '')}</p>
                        </div>
                    """, unsafe_allow_html=True)
            else:
                st.info("No sources registered.")
        except Exception:
            # Fallback if registry not found
            st.markdown("""
                <div style="
                    background: rgba(13, 23, 38, 0.65);
                    backdrop-filter: blur(14px);
                    border: 1px solid var(--border-subtle);
                    padding: 1.25rem 1.6rem;
                    border-radius: 14px;
                    margin-bottom: 1rem;
                ">
                    <h4 style="margin: 0 0 0.35rem 0; color: #38BDF8; font-size: 1.05rem; font-weight: 600;">Integrating stroke services in health-care systems: A practical approach</h4>
                    <p style="color: var(--text-dim); font-size: 0.82rem; margin: 0;">World Health Organization - Regional Office for South-East Asia • 2020</p>
                </div>
                <div style="
                    background: rgba(13, 23, 38, 0.65);
                    backdrop-filter: blur(14px);
                    border: 1px solid var(--border-subtle);
                    padding: 1.25rem 1.6rem;
                    border-radius: 14px;
                    margin-bottom: 1rem;
                ">
                    <h4 style="margin: 0 0 0.35rem 0; color: #38BDF8; font-size: 1.05rem; font-weight: 600;">Hyperacute ischemic stroke care—Current treatment and future directions</h4>
                    <p style="color: var(--text-dim); font-size: 0.82rem; margin: 0;">International Journal of Stroke / World Stroke Organization (Sage) • 2024</p>
                </div>
            """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
