import streamlit as st

def render_sidebar():
    with st.sidebar:
        # Branding Header with Glass Container
        st.markdown("""
            <div style="
                background: linear-gradient(135deg, rgba(6, 182, 212, 0.1) 0%, rgba(59, 130, 246, 0.05) 100%);
                border: 1px solid rgba(6, 182, 212, 0.2);
                border-radius: 14px;
                padding: 1.25rem 1rem;
                text-align: center;
                margin-bottom: 1.75rem;
                margin-top: 0.5rem;
                backdrop-filter: blur(12px);
            ">
                <div style="display: flex; align-items: center; justify-content: center; gap: 0.5rem; margin-bottom: 0.25rem;">
                    <span style="font-size: 1.4rem;">⚕️</span>
                    <h2 style="
                        margin: 0;
                        font-size: 1.35rem;
                        font-weight: 800;
                        background: linear-gradient(135deg, #FFFFFF 30%, #38BDF8 100%);
                        -webkit-background-clip: text;
                        -webkit-text-fill-color: transparent;
                        letter-spacing: 0.05em;
                    ">VERISTROKE</h2>
                </div>
                <p style="
                    color: var(--text-muted);
                    font-size: 0.78rem;
                    font-weight: 500;
                    margin: 0 0 0.75rem 0;
                    letter-spacing: 0.02em;
                ">Evidence-Grounded Clinical AI</p>
                <div style="
                    display: inline-flex;
                    align-items: center;
                    gap: 0.4rem;
                    background: rgba(16, 185, 129, 0.12);
                    border: 1px solid rgba(16, 185, 129, 0.3);
                    padding: 0.2rem 0.65rem;
                    border-radius: 9999px;
                ">
                    <span style="
                        width: 7px;
                        height: 7px;
                        background-color: #10B981;
                        border-radius: 50%;
                        display: inline-block;
                        animation: pulseDot 2s infinite;
                    "></span>
                    <span style="color: #34D399; font-size: 0.72rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em;">AI Online</span>
                </div>
            </div>
        """, unsafe_allow_html=True)
        
        # Initialize session state for navigation
        if 'current_page' not in st.session_state:
            st.session_state.current_page = "New Assessment"
            
        # Navigation Section
        st.markdown('<p style="color: var(--text-dim); font-size: 0.75rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 0.6rem; padding-left: 0.25rem;">Workspace</p>', unsafe_allow_html=True)
        
        # Navigation Buttons
        current_page = st.session_state.current_page
        
        if st.button("💬  New Assessment", key="nav_assessment", use_container_width=True, type="primary" if current_page == "New Assessment" else "secondary"):
            st.session_state.current_page = "New Assessment"
            st.rerun()
            
        if st.button("🕒  Assessment History", key="nav_history", use_container_width=True, type="primary" if current_page == "History" else "secondary"):
            st.session_state.current_page = "History"
            st.rerun()
            
        if st.button("📖  About VeriStroke", key="nav_about", use_container_width=True, type="primary" if current_page == "About VeriStroke" else "secondary"):
            st.session_state.current_page = "About VeriStroke"
            st.rerun()
            
        # Clinical Guardrails Badge
        st.markdown("""
            <div style="
                margin-top: 2rem;
                background: rgba(13, 23, 38, 0.6);
                border: 1px solid var(--border-subtle);
                border-radius: 12px;
                padding: 1rem;
            ">
                <div style="display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.35rem;">
                    <span style="font-size: 0.9rem;">🛡️</span>
                    <span style="color: var(--text-main); font-size: 0.82rem; font-weight: 600;">Clinical Guardrails</span>
                </div>
                <p style="color: var(--text-muted); font-size: 0.75rem; line-height: 1.4; margin: 0;">
                    Zero hallucination policy. All recommendations strictly verified against indexed guidelines.
                </p>
            </div>
        """, unsafe_allow_html=True)
        
        # Spacer
        st.markdown("<br>" * 4, unsafe_allow_html=True)
        
        # Footer
        st.markdown("""
            <div style="text-align: center; padding-top: 1rem; border-top: 1px solid var(--border-subtle);">
                <p style="color: var(--text-dim); font-size: 0.72rem; margin-bottom: 0.2rem;">VeriStroke Clinical RAG System</p>
                <p style="color: var(--primary-cyan); font-size: 0.75rem; font-style: italic; margin-top: 0; font-weight: 500;">"Don't just answer. Show the evidence."</p>
            </div>
        """, unsafe_allow_html=True)
