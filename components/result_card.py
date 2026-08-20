import streamlit as st
from typing import Dict, Any, List, Optional
from components.status_badge import render_status_badge

def render_insufficient_evidence(result: Dict[str, Any]):
    st.markdown("""
<div style="background: linear-gradient(135deg, rgba(239, 68, 68, 0.08) 0%, rgba(13, 23, 38, 0.7) 100%); border: 1px solid rgba(239, 68, 68, 0.3); border-left: 4px solid #EF4444; padding: 1.5rem 1.75rem; border-radius: 14px; margin-bottom: 2rem; backdrop-filter: blur(16px); box-shadow: 0 10px 30px -10px rgba(0,0,0,0.5);">
<h3 style="color: #F87171; margin: 0 0 0.5rem 0; font-size: 1.25rem; font-weight: 700;">Insufficient Evidence</h3>
<p style="font-size: 1.02rem; margin: 0; color: #E2E8F0; line-height: 1.5;">VeriStroke could not retrieve sufficient clinical evidence to support a reliable recommendation for this query.</p>
</div>
""", unsafe_allow_html=True)
    
    safety_status = result.get("safety_status", "")
    if safety_status and safety_status.startswith("Refused"):
        reason = safety_status.replace('Refused: ', '')
        st.markdown(f"""
<div style="background: rgba(13, 23, 38, 0.6); border: 1px solid var(--border-subtle); padding: 1rem 1.25rem; border-radius: 10px; margin-bottom: 1.25rem;">
<span style="color: #F87171; font-weight: 600; font-size: 0.9rem;">Reason for Guardrail Refusal:</span>
<span style="color: var(--text-main); font-size: 0.9rem; margin-left: 0.4rem;">{reason}</span>
</div>
""", unsafe_allow_html=True)
        
    st.info("💡 **Clinical Tip:** Try asking a more specific question, specifying patient demographics, time window, or checking guideline phrasing.")

    supporting_evidence = result.get("supporting_evidence", [])
    citations = result.get("citations", [])
    
    if supporting_evidence:
        st.markdown('<h3 style="margin-top: 2rem; color: var(--text-main);">Retrieved Passages (Below Threshold)</h3>', unsafe_allow_html=True)
        for ev in supporting_evidence:
            st.markdown(f"> {ev.get('text', '')}")
            st.caption(f"Source: {ev.get('document', 'Unknown')} — {ev.get('section', '')} (Page {ev.get('page', '?')})")
            st.markdown("---")
            
    if citations:
        st.markdown('<h3 style="margin-top: 1.5rem; color: var(--text-main);">Citations</h3>', unsafe_allow_html=True)
        for i, cit in enumerate(citations):
            st.caption(f"[{i+1}] {cit.get('document', '')} — {cit.get('section', '')}")

def render_result(question: str, result: Dict[str, Any]):
    st.markdown("""
<div style="height: 1px; background: linear-gradient(90deg, transparent, rgba(6, 182, 212, 0.3), transparent); margin: 2.5rem 0 2rem 0;"></div>
<div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 1.25rem;">
<h2 style="margin: 0; font-size: 1.65rem; font-weight: 700; background: linear-gradient(135deg, #FFFFFF 40%, #93C5FD 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">Assessment Result</h2>
<span style="background: rgba(6, 182, 212, 0.1); border: 1px solid rgba(6, 182, 212, 0.25); color: #38BDF8; font-size: 0.72rem; font-weight: 700; padding: 0.2rem 0.6rem; border-radius: 9999px; text-transform: uppercase; letter-spacing: 0.05em;">Verified Grounding</span>
</div>
""", unsafe_allow_html=True)
    
    # Question Card
    st.markdown(f"""
<div style="background: rgba(13, 23, 38, 0.65); backdrop-filter: blur(16px); border: 1px solid var(--border-subtle); border-left: 3px solid var(--primary-cyan); padding: 1.1rem 1.4rem; border-radius: 12px; margin-bottom: 1.5rem; box-shadow: 0 4px 20px -5px rgba(0,0,0,0.3);">
<p style="color: var(--primary-cyan); font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; margin: 0 0 0.35rem 0;">Clinical Inquiry</p>
<h4 style="margin: 0; font-weight: 600; color: #FFFFFF; font-size: 1.15rem; line-height: 1.4;">{question}</h4>
</div>
""", unsafe_allow_html=True)
    
    # Status Badge
    evidence_status = result.get("evidence_status", "Insufficient Evidence")
    safety_status = result.get("safety_status", "")
    render_status_badge(evidence_status, safety_status)
    
    # Branching logic for Insufficient Evidence or Refusals
    if evidence_status == "Insufficient Evidence" or (safety_status and safety_status.startswith("Refused")):
        render_insufficient_evidence(result)
        return

    # Normal Answer Card
    st.markdown("""
<p style="color: var(--primary-cyan); font-weight: 700; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 0.4rem; margin-top: 1.25rem;">AI-Grounded Clinical Recommendation</p>
""", unsafe_allow_html=True)
    
    clinical_summary = result.get("clinical_summary")
    recommendation = result.get("recommendation")
    
    summary_html = f'<div style="font-size: 1.12rem; line-height: 1.65; color: #F1F5F9; font-weight: 500; margin-bottom: 1.25rem;">{clinical_summary}</div>' if clinical_summary else ''
    divider_html = '<div style="height: 1px; background: rgba(255,255,255,0.08); margin: 1.25rem 0;"></div>' if (clinical_summary and recommendation) else ''
    rec_html = f'<div style="background: rgba(6, 182, 212, 0.06); border: 1px solid rgba(6, 182, 212, 0.2); border-radius: 12px; padding: 1.25rem 1.5rem; margin-top: 0.75rem;"><span style="display: inline-block; color: var(--primary-cyan); font-size: 0.75rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 0.4rem;">Direct Clinical Action</span><div style="font-size: 1.05rem; line-height: 1.6; color: #FFFFFF; font-weight: 500;">{recommendation}</div></div>' if recommendation else ''

    st.markdown(f"""
<div style="background: linear-gradient(135deg, rgba(13, 23, 38, 0.85) 0%, rgba(18, 32, 54, 0.75) 100%); backdrop-filter: blur(20px); border: 1px solid rgba(6, 182, 212, 0.25); padding: 1.75rem 2rem; border-radius: 16px; margin-bottom: 2rem; box-shadow: 0 15px 35px -10px rgba(0, 0, 0, 0.6), 0 0 25px -5px rgba(6, 182, 212, 0.15);">
{summary_html}
{divider_html}
{rec_html}
</div>
""", unsafe_allow_html=True)

    # Citations & Evidence Sections
    citations = result.get("citations", [])
    supporting_evidence = result.get("supporting_evidence", [])
    
    if citations or supporting_evidence:
        st.markdown("""
<div style="display: flex; align-items: center; gap: 0.6rem; margin-top: 2.75rem; margin-bottom: 0.5rem;">
<span style="font-size: 1.2rem;">📑</span>
<h3 style="margin: 0; font-size: 1.35rem; font-weight: 700; background: linear-gradient(135deg, #FFFFFF 40%, #38BDF8 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">Traceable Evidence & Citations</h3>
</div>
<p style="color: var(--text-muted); font-size: 0.88rem; margin: 0 0 1.25rem 0;">All claims are grounded in the peer-reviewed sources below.</p>
""", unsafe_allow_html=True)
        
        from components.citation_card import render_citations
        from components.evidence_card import render_supporting_evidence
        
        render_citations(citations)
        render_supporting_evidence(supporting_evidence)
