import streamlit as st
from typing import Dict, Any, List

def render_citations(citations: List[Dict[str, Any]]):
    if not citations:
        return
        
    st.markdown("""
<div style="margin-top: 1rem; margin-bottom: 0.75rem;">
<p style="color: var(--text-dim); font-size: 0.75rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; margin: 0;">Verified Sources</p>
</div>
""", unsafe_allow_html=True)
    
    for i, cit in enumerate(citations):
        document = cit.get("document", "Unknown Document")
        section = cit.get("section", "General Guidance")
        page = cit.get("page", "")
        chunk_id = cit.get("chunk_id", "")
        
        page_html = f'<div style="background: linear-gradient(135deg, #06B6D4 0%, #3B82F6 100%); color: #FFFFFF; padding: 0.3rem 0.75rem; border-radius: 9999px; font-weight: 700; font-size: 0.75rem; letter-spacing: 0.04em; box-shadow: 0 4px 12px -2px rgba(6, 182, 212, 0.4); white-space: nowrap;">Page {page}</div>' if page else ''
        chunk_html = f'<div style="color: var(--text-dim); font-size: 0.72rem; margin-top: 0.4rem; margin-left: 1.8rem; font-family: monospace;">CHUNK ID: {chunk_id}</div>' if chunk_id else ''

        st.markdown(f"""
<div style="background: rgba(13, 23, 38, 0.65); backdrop-filter: blur(14px); border: 1px solid var(--border-subtle); border-left: 3px solid var(--primary-cyan); padding: 1.15rem 1.4rem; border-radius: 12px; margin-bottom: 0.85rem; box-shadow: 0 4px 15px -4px rgba(0,0,0,0.3); transition: all 0.25s ease;">
<div style="display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem;">
<div style="flex: 1;">
<div style="display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.3rem;">
<span style="background: rgba(6, 182, 212, 0.15); color: #38BDF8; font-size: 0.72rem; font-weight: 700; padding: 0.15rem 0.5rem; border-radius: 6px;">[{i+1}]</span>
<span style="color: #F8FAFC; font-weight: 600; font-size: 0.98rem;">{document}</span>
</div>
<div style="color: var(--text-muted); font-size: 0.86rem; margin-left: 1.8rem;">
<span style="color: var(--text-dim);">Section:</span> {section}
</div>
{chunk_html}
</div>
<div>{page_html}</div>
</div>
</div>
""", unsafe_allow_html=True)
