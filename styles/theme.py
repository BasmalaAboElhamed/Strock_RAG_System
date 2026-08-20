import streamlit as st

def apply_theme():
    """
    Injects global CSS to style the Streamlit app with a modern,
    premium, glassmorphism AI SaaS theme.
    """
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

        /* ── CSS Variables ── */
        :root {
            --bg-base: #070E18;
            --bg-surface: rgba(13, 23, 38, 0.7);
            --bg-surface-elevated: rgba(18, 32, 54, 0.75);
            --bg-surface-hover: rgba(24, 42, 70, 0.85);
            --border-subtle: rgba(255, 255, 255, 0.08);
            --border-hover: rgba(6, 182, 212, 0.4);
            --border-active: rgba(6, 182, 212, 0.7);
            
            --primary-cyan: #06B6D4;
            --primary-blue: #3B82F6;
            --primary-indigo: #6366F1;
            --primary-teal: #14B8A6;
            --primary-gradient: linear-gradient(135deg, #06B6D4 0%, #3B82F6 100%);
            --primary-gradient-hover: linear-gradient(135deg, #22D3EE 0%, #60A5FA 100%);
            
            --text-main: #F8FAFC;
            --text-muted: #94A3B8;
            --text-dim: #64748B;
            
            --status-success: #10B981;
            --status-warning: #F59E0B;
            --status-danger: #EF4444;
            --status-info: #06B6D4;
            
            --radius-sm: 8px;
            --radius-md: 12px;
            --radius-lg: 16px;
            --radius-pill: 9999px;
            
            --glow-cyan: 0 0 20px -5px rgba(6, 182, 212, 0.35);
            --glow-blue: 0 0 25px -5px rgba(59, 130, 246, 0.35);
            --shadow-card: 0 10px 30px -10px rgba(0, 0, 0, 0.5), 0 0 1px 1px rgba(255, 255, 255, 0.05);
            --shadow-card-hover: 0 20px 40px -15px rgba(6, 182, 212, 0.2), 0 0 1px 1px rgba(6, 182, 212, 0.35);
        }

        /* ── Base App Background with Radial Mesh Glow ── */
        .stApp {
            background-color: var(--bg-base) !important;
            background-image: 
                radial-gradient(circle at 12% 15%, rgba(6, 182, 212, 0.08) 0%, transparent 40%),
                radial-gradient(circle at 88% 20%, rgba(99, 102, 241, 0.07) 0%, transparent 45%),
                radial-gradient(circle at 50% 85%, rgba(20, 184, 166, 0.05) 0%, transparent 50%) !important;
            background-attachment: fixed !important;
            color: var(--text-main) !important;
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
        }

        .stAppHeader {
            background-color: transparent !important;
        }

        /* ── Global Typography ── */
        h1, h2, h3, h4, h5, h6, p, span, div, label {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            letter-spacing: -0.01em;
        }

        code, pre {
            font-family: 'JetBrains Mono', monospace !important;
        }

        .stMarkdown {
            color: var(--text-main);
        }

        /* ── Modern Keyframe Animations ── */
        @keyframes fadeIn {
            from {
                opacity: 0;
                transform: translateY(6px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        @keyframes pulseDot {
            0% {
                box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7);
            }
            70% {
                box-shadow: 0 0 0 6px rgba(16, 185, 129, 0);
            }
            100% {
                box-shadow: 0 0 0 0 rgba(16, 185, 129, 0);
            }
        }

        .animate-fade-in {
            animation: fadeIn 0.4s cubic-bezier(0.16, 1, 0.3, 1) forwards;
        }

        /* ── Glassmorphism Cards ── */
        .glass-card {
            background: var(--bg-surface);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-lg);
            padding: 1.5rem 1.75rem;
            box-shadow: var(--shadow-card);
            transition: all 0.3s cubic-bezier(0.16, 1, 0.3, 1);
            animation: fadeIn 0.35s ease-out forwards;
        }

        .glass-card:hover {
            border-color: var(--border-hover);
            box-shadow: var(--shadow-card-hover);
            transform: translateY(-2px);
        }

        /* ── Sidebar Redesign ── */
        [data-testid="stSidebar"] {
            background-color: rgba(7, 14, 24, 0.85) !important;
            backdrop-filter: blur(20px) !important;
            -webkit-backdrop-filter: blur(20px) !important;
            border-right: 1px solid var(--border-subtle) !important;
        }

        [data-testid="stSidebar"] hr {
            border-color: var(--border-subtle) !important;
        }

        /* ── Input Areas (Textarea & Text Input) ── */
        .stTextArea textarea, .stTextInput input {
            background: rgba(13, 23, 38, 0.75) !important;
            backdrop-filter: blur(12px) !important;
            -webkit-backdrop-filter: blur(12px) !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: var(--radius-md) !important;
            color: var(--text-main) !important;
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-size: 1rem !important;
            padding: 0.9rem 1.1rem !important;
            transition: all 0.25s ease !important;
            box-shadow: inset 0 2px 4px rgba(0, 0, 0, 0.3) !important;
        }

        .stTextArea textarea:focus, .stTextInput input:focus {
            border-color: var(--primary-cyan) !important;
            box-shadow: 0 0 0 2px rgba(6, 182, 212, 0.25), 0 0 20px -5px rgba(6, 182, 212, 0.4) !important;
            outline: none !important;
        }

        .stTextArea textarea::placeholder, .stTextInput input::placeholder {
            color: var(--text-dim) !important;
        }

        /* ── Selectbox Styling ── */
        .stSelectbox > div > div {
            background: rgba(13, 23, 38, 0.75) !important;
            backdrop-filter: blur(12px) !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: var(--radius-sm) !important;
            color: var(--text-main) !important;
            transition: all 0.25s ease !important;
        }

        .stSelectbox > div > div:hover {
            border-color: var(--border-hover) !important;
        }

        /* ── Buttons Redesign ── */
        /* Primary Buttons */
        .stButton > button[kind="primary"], .stButton > button[data-testid="baseButton-primary"] {
            background: var(--primary-gradient) !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            font-size: 1rem !important;
            border: 1px solid rgba(255, 255, 255, 0.2) !important;
            border-radius: var(--radius-md) !important;
            padding: 0.65rem 1.5rem !important;
            box-shadow: 0 4px 15px -3px rgba(6, 182, 212, 0.4), inset 0 1px 1px rgba(255, 255, 255, 0.3) !important;
            transition: all 0.25s cubic-bezier(0.16, 1, 0.3, 1) !important;
            letter-spacing: 0.02em !important;
        }

        .stButton > button[kind="primary"]:hover, .stButton > button[data-testid="baseButton-primary"]:hover {
            background: var(--primary-gradient-hover) !important;
            transform: translateY(-2px) scale(1.005) !important;
            box-shadow: 0 8px 25px -4px rgba(6, 182, 212, 0.6), inset 0 1px 1px rgba(255, 255, 255, 0.4) !important;
        }

        .stButton > button[kind="primary"]:active, .stButton > button[data-testid="baseButton-primary"]:active {
            transform: translateY(0) scale(0.99) !important;
        }

        /* Secondary / Generic Buttons */
        .stButton > button[kind="secondary"], .stButton > button[data-testid="baseButton-secondary"], .stButton > button:not([kind="primary"]):not([data-testid="baseButton-primary"]) {
            background: rgba(18, 32, 54, 0.6) !important;
            backdrop-filter: blur(10px) !important;
            -webkit-backdrop-filter: blur(10px) !important;
            color: var(--text-main) !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: var(--radius-md) !important;
            font-weight: 500 !important;
            font-size: 0.92rem !important;
            padding: 0.55rem 1.1rem !important;
            transition: all 0.25s cubic-bezier(0.16, 1, 0.3, 1) !important;
        }

        .stButton > button[kind="secondary"]:hover, .stButton > button[data-testid="baseButton-secondary"]:hover, .stButton > button:not([kind="primary"]):not([data-testid="baseButton-primary"]):hover {
            background: rgba(24, 42, 70, 0.85) !important;
            border-color: var(--border-hover) !important;
            color: #FFFFFF !important;
            transform: translateY(-2px) !important;
            box-shadow: 0 6px 20px -5px rgba(6, 182, 212, 0.25) !important;
        }

        /* ── Expanders (Evidence pass) ── */
        .streamlit-expanderHeader {
            background: rgba(13, 23, 38, 0.6) !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: var(--radius-md) !important;
            color: var(--text-main) !important;
            font-weight: 600 !important;
            padding: 0.85rem 1.25rem !important;
            transition: all 0.2s ease !important;
        }

        .streamlit-expanderHeader:hover {
            background: rgba(18, 32, 54, 0.8) !important;
            border-color: var(--border-hover) !important;
        }

        .streamlit-expanderContent {
            background: rgba(10, 18, 30, 0.5) !important;
            border-bottom-left-radius: var(--radius-md) !important;
            border-bottom-right-radius: var(--radius-md) !important;
            border: 1px solid var(--border-subtle) !important;
            border-top: none !important;
            padding: 1.25rem !important;
        }

        /* ── Status Container ── */
        [data-testid="stStatusWidget"] {
            background: rgba(13, 23, 38, 0.85) !important;
            backdrop-filter: blur(16px) !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: var(--radius-md) !important;
            box-shadow: var(--shadow-card) !important;
        }

        /* ── Alert & Info Boxes ── */
        .stAlert {
            background: rgba(13, 23, 38, 0.7) !important;
            backdrop-filter: blur(12px) !important;
            border-radius: var(--radius-md) !important;
            border: 1px solid var(--border-subtle) !important;
        }

        /* ── Custom Scrollbar ── */
        ::-webkit-scrollbar {
            width: 7px;
            height: 7px;
        }
        ::-webkit-scrollbar-track {
            background: rgba(7, 14, 24, 0.5);
        }
        ::-webkit-scrollbar-thumb {
            background: rgba(255, 255, 255, 0.15);
            border-radius: var(--radius-pill);
        }
        ::-webkit-scrollbar-thumb:hover {
            background: var(--primary-cyan);
        }
        </style>
    """, unsafe_allow_html=True)
