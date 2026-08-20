import streamlit as st
import logging
import traceback
from typing import Dict, Any, List, Optional

from pipeline import StrokeRAGPipeline

logger = logging.getLogger(__name__)

@st.cache_resource(show_spinner="Loading VeriStroke Models...")
def get_pipeline() -> StrokeRAGPipeline:
    """
    Initialize and cache the pipeline.
    This avoids reloading large models on every UI interaction.
    """
    logger.info("Initializing StrokeRAGPipeline for Streamlit...")
    return StrokeRAGPipeline()

def run_assessment(question: str) -> Dict[str, Any]:
    """
    Execute a query against the RAG pipeline.
    Catches exceptions and returns a standardized error dict if it fails.
    """
    try:
        pipeline = get_pipeline()
        return pipeline.process_query(question)
    except Exception as e:
        logger.error(f"Pipeline execution failed: {e}\n{traceback.format_exc()}")
        
        error_str = str(e).lower()
        if "connection" in error_str or "ollama" in error_str or "timeout" in error_str:
            friendly_message = "VeriStroke is temporarily unable to reach the evidence engine."
        else:
            friendly_message = "An unexpected error occurred while processing your request. Please try again."
            
        return {
            "clinical_summary": None,
            "recommendation": None,
            "evidence_status": "Insufficient Evidence",
            "supporting_evidence": [],
            "citations": [],
            "safety_status": f"Refused: {friendly_message}",
            "validation": {
                "schema_valid": False,
                "citations_valid": False,
                "claims_supported": False,
                "hallucination_check": False
            }
        }
