import streamlit as st
from typing import Dict, Any, List

def render_supporting_evidence(evidence: List[Dict[str, Any]]):
    if not evidence:
        return
        
    st.markdown("""
        <div style="margin-top: 1.5rem; margin-bottom: 0.75rem;">
            <p style="
                color: var(--text-dim);
                font-size: 0.75rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                margin: 0;
            ">Extracted Evidence Passages</p>
        </div>
    """, unsafe_allow_html=True)
    
    for i, ev in enumerate(evidence):
        document = ev.get("document", "Clinical Guideline")
        section = ev.get("section", "")
        page = ev.get("page", "")
        text = ev.get("text", "")
        chunk_id = ev.get("chunk_id", "")
        
        header_text = f"📄 [{i+1}] {document}"
        if section:
            header_text += f" — {section}"
            
        with st.expander(header_text):
            if page:
                st.markdown(f"""
                    <div style="
                        display: inline-flex;
                        align-items: center;
                        gap: 0.4rem;
                        background: rgba(6, 182, 212, 0.12);
                        border: 1px solid rgba(6, 182, 212, 0.25);
                        color: #38BDF8;
                        padding: 0.2rem 0.6rem;
                        border-radius: 6px;
                        font-weight: 700;
                        font-size: 0.75rem;
                        margin-bottom: 0.75rem;
                        letter-spacing: 0.04em;
                    ">
                        PAGE {page}
                    </div>
                """, unsafe_allow_html=True)
            
            st.markdown(f"""
                <div style="
                    background: rgba(7, 14, 24, 0.6);
                    padding: 1.1rem 1.35rem;
                    border-radius: 10px;
                    border: 1px solid rgba(255, 255, 255, 0.06);
                ">
                    <p style="font-size: 0.94rem; line-height: 1.65; color: #E2E8F0; margin: 0; font-style: italic;">
                        "{text}"
                    </p>
                </div>
            """, unsafe_allow_html=True)
            
            metadata_items = []
            if chunk_id:
                metadata_items.append(f"CHUNK ID: {chunk_id}")
            if metadata_items:
                st.markdown(f"<p style='color: var(--text-dim); font-size: 0.72rem; margin-top: 0.65rem; margin-bottom: 0; font-family: monospace;'>{' | '.join(metadata_items)}</p>", unsafe_allow_html=True)
