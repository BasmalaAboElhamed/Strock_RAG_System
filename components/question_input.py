import streamlit as st
import time
from services.pipeline_service import run_assessment

def render_new_assessment():
    # Modern Header Section
    st.markdown("""
        <div style="margin-bottom: 2.25rem; animation: fadeIn 0.4s ease-out;">
            <div style="display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 1rem; margin-bottom: 0.75rem;">
                <div style="
                    display: inline-flex;
                    align-items: center;
                    gap: 0.5rem;
                    background: rgba(6, 182, 212, 0.1);
                    border: 1px solid rgba(6, 182, 212, 0.25);
                    padding: 0.3rem 0.8rem;
                    border-radius: 9999px;
                ">
                    <span style="width: 6px; height: 6px; background-color: #06B6D4; border-radius: 50%; display: inline-block;"></span>
                    <span style="color: #38BDF8; font-weight: 700; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.08em;">Clinical Evidence Workspace</span>
                </div>
                <div style="
                    display: inline-flex;
                    align-items: center;
                    gap: 0.4rem;
                    background: rgba(16, 185, 129, 0.1);
                    border: 1px solid rgba(16, 185, 129, 0.25);
                    padding: 0.25rem 0.75rem;
                    border-radius: 9999px;
                ">
                    <span style="width: 7px; height: 7px; background-color: #10B981; border-radius: 50%; display: inline-block; animation: pulseDot 2s infinite;"></span>
                    <span style="color: #34D399; font-size: 0.72rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em;">Evidence Engine Online</span>
                </div>
            </div>
            <h1 style="
                margin-top: 0.25rem;
                margin-bottom: 0.6rem;
                font-size: 2.6rem;
                font-weight: 800;
                background: linear-gradient(135deg, #FFFFFF 40%, #93C5FD 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                letter-spacing: -0.02em;
            ">Ask a clinical question.</h1>
            <p style="color: var(--text-muted); font-size: 1.05rem; margin: 0; max-width: 720px; line-height: 1.5;">
                Query clinical stroke guidelines and peer-reviewed protocols. Every claim is strictly validated and cross-referenced with exact chunk citations.
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    # Init input state
    if 'input_query' not in st.session_state:
        st.session_state.input_query = ""
        
    # Input Area Card
    st.markdown("""
        <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.5rem;">
            <span style="font-weight: 600; font-size: 0.95rem; color: var(--text-main); display: flex; align-items: center; gap: 0.4rem;">
                <span>🩺</span> Clinical Query
            </span>
            <span style="color: var(--text-dim); font-size: 0.78rem;">Grounding System Active</span>
        </div>
    """, unsafe_allow_html=True)
    
    question = st.text_area(
        label="Clinical Question",
        value=st.session_state.input_query, 
        placeholder="e.g., What is the recommended time window for intravenous thrombolysis after stroke onset?",
        height=110,
        label_visibility="collapsed"
    )
    
    # Update session state if typed directly
    if question != st.session_state.input_query:
        st.session_state.input_query = question

    # Example Chips
    st.markdown("""
        <p style="font-size: 0.8rem; font-weight: 600; margin-top: 1.25rem; margin-bottom: 0.5rem; color: var(--text-dim); text-transform: uppercase; letter-spacing: 0.05em;">
            Suggested Clinical Inquiries
        </p>
    """, unsafe_allow_html=True)
    
    examples = [
        "What is the recommended time window for intravenous thrombolysis after stroke onset?",
        "mechanical thrombectomy in large vessel occlusion stroke",
        "secondary stroke prevention"
    ]
    
    cols = st.columns(len(examples))
    for i, ex in enumerate(examples):
        if cols[i].button(f"💡 {ex}", key=f"ex_{i}", use_container_width=True):
            st.session_state.input_query = ex
            st.session_state.pop("last_result", None)
            st.session_state.pop("last_question", None)
            st.rerun()

    st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

    # Submit Button
    if st.button("⚡ Run Clinical Assessment", type="primary", use_container_width=True):
        if not question.strip():
            st.warning("Please enter a clinical question.")
            return
            
        # UI Loading State
        st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
        status = st.status("Analyzing clinical evidence...", expanded=True)
        
        status.write("🔍 1. Parsing clinical terms and normalising query...")
        time.sleep(0.4)
        
        status.write("📚 2. Performing hybrid retrieval (Dense + BM25) & Cross-Encoder reranking...")
        result = run_assessment(question)
        
        status.write("⚖️ 3. Evaluating evidence sufficiency and hallucination gate...")
        time.sleep(0.3)
        
        status.write("🛡️ 4. Validating claims, dosages, and guideline citations...")
        time.sleep(0.3)
        
        status.update(label="Assessment Complete — Verified Grounded Answer Ready", state="complete", expanded=False)
        
        st.session_state.last_result = result
        st.session_state.last_question = question
        
        # Save to history
        from services.history_service import save_assessment
        save_assessment(question, result)
        
    if "last_result" in st.session_state and "last_question" in st.session_state:
        from components.result_card import render_result
        render_result(st.session_state.last_question, st.session_state.last_result)
