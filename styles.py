"""
styles.py - Global Design System & Component Styling for Streamlit App
Provides consistent CSS variables, component classes, and responsive styles
for both Dark and Light modes.
"""

def get_theme_tokens(is_dark: bool = True) -> dict:
    if is_dark:
        return {
            "bg_app": "#0B0F17",
            "fg_app": "#F3F4F6",
            "panel_bg": "#13171F",
            "card_bg": "#191F2C",
            "border_col": "#2A3447",
            "header_bg": "#101623",
            "sub_fg": "#94A3B8",
            "table_th": "#1A2234",
            "table_td": "#E2E8F0",
            "hover_bg": "#1E273A",
            "accent": "#14B8A6",
            "accent_hover": "#0D9488",
            "accent_subtle": "rgba(20, 184, 166, 0.12)",
            "btn_pri_bg": "#14B8A6",
            "btn_pri_fg": "#042F2E",
            "badge_bg": "#1A2333",
            "badge_fg": "#38BDF8",
            # Semantic status colors
            "status_low_bg": "rgba(16, 185, 129, 0.15)",
            "status_low_fg": "#34D399",
            "status_low_border": "#059669",
            "status_med_bg": "rgba(245, 158, 11, 0.15)",
            "status_med_fg": "#FBBF24",
            "status_med_border": "#D97706",
            "status_high_bg": "rgba(249, 115, 22, 0.15)",
            "status_high_fg": "#FB923C",
            "status_high_border": "#EA580C",
            "status_crit_bg": "rgba(239, 68, 68, 0.15)",
            "status_crit_fg": "#F87171",
            "status_crit_border": "#DC2626",
            # Match / Mismatch
            "match_bg": "rgba(16, 185, 129, 0.15)",
            "match_fg": "#34D399",
            "mismatch_bg": "rgba(239, 68, 68, 0.15)",
            "mismatch_fg": "#F87171",
        }
    else:
        return {
            "bg_app": "#F8FAFC",
            "fg_app": "#0F172A",
            "panel_bg": "#FFFFFF",
            "card_bg": "#F1F5F9",
            "border_col": "#CBD5E1",
            "header_bg": "#FFFFFF",
            "sub_fg": "#64748B",
            "table_th": "#F1F5F9",
            "table_td": "#1E293B",
            "hover_bg": "#F8FAFC",
            "accent": "#0D9488",
            "accent_hover": "#0F766E",
            "accent_subtle": "rgba(13, 148, 136, 0.1)",
            "btn_pri_bg": "#0D9488",
            "btn_pri_fg": "#FFFFFF",
            "badge_bg": "#E0F2FE",
            "badge_fg": "#0284C7",
            # Semantic status colors
            "status_low_bg": "#ECFDF5",
            "status_low_fg": "#065F46",
            "status_low_border": "#A7F3D0",
            "status_med_bg": "#FFFBEB",
            "status_med_fg": "#92400E",
            "status_med_border": "#FDE68A",
            "status_high_bg": "#FFF7ED",
            "status_high_fg": "#9A3412",
            "status_high_border": "#FED7AA",
            "status_crit_bg": "#FEF2F2",
            "status_crit_fg": "#991B1B",
            "status_crit_border": "#FECACA",
            # Match / Mismatch
            "match_bg": "#ECFDF5",
            "match_fg": "#065F46",
            "mismatch_bg": "#FEF2F2",
            "mismatch_fg": "#991B1B",
        }


def get_custom_css(is_dark: bool = True) -> str:
    tokens = get_theme_tokens(is_dark)
    return f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

    :root {{
        --accent: {tokens['accent']};
        --accent-hover: {tokens['accent_hover']};
        --accent-subtle: {tokens['accent_subtle']};
        --bg-app: {tokens['bg_app']};
        --fg-app: {tokens['fg_app']};
        --panel-bg: {tokens['panel_bg']};
        --card-bg: {tokens['card_bg']};
        --border-col: {tokens['border_col']};
        --sub-fg: {tokens['sub_fg']};
    }}

    html, body, [class*="css"], .stApp {{
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
        background-color: {tokens['bg_app']} !important;
        color: {tokens['fg_app']} !important;
    }}

    /* Typography */
    .stApp p, .stApp span, .stApp div, .stApp label, .stApp li, .stApp td, .stApp th {{
        color: {tokens['fg_app']};
    }}
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6 {{
        color: {tokens['fg_app']};
        font-weight: 700 !important;
        letter-spacing: -0.02em !important;
    }}
    .stCaption, [data-testid="stCaptionContainer"] p {{
        color: {tokens['sub_fg']} !important;
        font-size: 0.8rem !important;
    }}

    /* Global scrollbar */
    ::-webkit-scrollbar {{
        width: 6px;
        height: 6px;
    }}
    ::-webkit-scrollbar-track {{
        background: {tokens['bg_app']};
    }}
    ::-webkit-scrollbar-thumb {{
        background: {tokens['border_col']};
        border-radius: 4px;
    }}
    ::-webkit-scrollbar-thumb:hover {{
        background: {tokens['accent']};
    }}

    /* Header Banner - Responsive with Flex Wrap */
    .header-box {{
        background: {tokens['panel_bg']};
        border: 1px solid {tokens['border_col']};
        border-radius: 10px;
        padding: 1.1rem 1.4rem;
        margin-bottom: 1.25rem;
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.85rem;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
    }}
    .header-text-container {{
        flex: 1 1 340px;
    }}
    .header-title {{
        font-size: clamp(1.05rem, 1.8vw, 1.35rem);
        font-weight: 700;
        color: {tokens['fg_app']};
        margin: 0;
        line-height: 1.3;
    }}
    .header-sub {{
        font-size: 0.8rem;
        color: {tokens['sub_fg']};
        margin-top: 0.3rem;
    }}
    .header-badge {{
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        border: 1px solid {tokens['border_col']};
        background: {tokens['card_bg']};
        color: {tokens['accent']};
        padding: 0.35rem 0.75rem;
        font-size: 0.72rem;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        border-radius: 6px;
        white-space: nowrap;
    }}
    .header-badge .badge-dot {{
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background-color: {tokens['accent']};
        display: inline-block;
    }}

    /* Metric Panels / KPI Cards */
    .metric-panel {{
        background: {tokens['panel_bg']};
        border: 1px solid {tokens['border_col']};
        border-radius: 10px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.85rem;
        height: 100%;
        min-height: 108px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        transition: transform 0.15s ease, border-color 0.15s ease;
    }}
    .metric-panel:hover {{
        border-color: {tokens['accent']};
        transform: translateY(-1px);
    }}
    .metric-lbl {{
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        color: {tokens['sub_fg']};
        letter-spacing: 0.5px;
    }}
    .metric-val {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.35rem;
        font-weight: 700;
        color: {tokens['fg_app']};
        margin: 0.3rem 0;
        word-break: break-word;
    }}
    .metric-foot {{
        font-size: 0.73rem;
        color: {tokens['sub_fg']};
    }}

    /* Numbered Step Grid (User Guide) */
    .step-card {{
        background: {tokens['panel_bg']};
        border: 1px solid {tokens['border_col']};
        border-radius: 10px;
        padding: 1rem 1.15rem;
        height: 100%;
        display: flex;
        flex-direction: column;
        transition: border-color 0.15s ease;
    }}
    .step-card:hover {{
        border-color: {tokens['accent']};
    }}
    .step-num {{
        width: 26px;
        height: 26px;
        border-radius: 6px;
        background: {tokens['accent_subtle']};
        color: {tokens['accent']};
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 0.78rem;
        font-family: 'JetBrains Mono', monospace;
        margin-bottom: 0.6rem;
    }}
    .step-title {{
        font-weight: 700;
        font-size: 0.88rem;
        margin-bottom: 0.4rem;
        color: {tokens['fg_app']};
    }}
    .step-desc {{
        font-size: 0.78rem;
        color: {tokens['sub_fg']};
        line-height: 1.45;
    }}

    /* Semantic Status Badges */
    .status-pill {{
        display: inline-block;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        font-weight: 700;
        padding: 0.18rem 0.55rem;
        border-radius: 4px;
        text-align: center;
        letter-spacing: 0.4px;
    }}
    .status-LOW {{
        background-color: {tokens['status_low_bg']};
        color: {tokens['status_low_fg']};
        border: 1px solid {tokens['status_low_border']};
    }}
    .status-MEDIUM {{
        background-color: {tokens['status_med_bg']};
        color: {tokens['status_med_fg']};
        border: 1px solid {tokens['status_med_border']};
    }}
    .status-HIGH {{
        background-color: {tokens['status_high_bg']};
        color: {tokens['status_high_fg']};
        border: 1px solid {tokens['status_high_border']};
    }}
    .status-CRITICAL, .status-DANGER {{
        background-color: {tokens['status_crit_bg']};
        color: {tokens['status_crit_fg']};
        border: 1px solid {tokens['status_crit_border']};
    }}
    .status-MATCH {{
        background-color: {tokens['match_bg']};
        color: {tokens['match_fg']};
        border: 1px solid {tokens['status_low_border']};
    }}
    .status-MISMATCH {{
        background-color: {tokens['mismatch_bg']};
        color: {tokens['mismatch_fg']};
        border: 1px solid {tokens['status_crit_border']};
    }}
    .status-DEFAULT {{
        background-color: {tokens['card_bg']};
        color: {tokens['fg_app']};
        border: 1px solid {tokens['border_col']};
    }}

    /* Custom Tables with Smooth Scrolling */
    .custom-table-wrap {{
        border: 1px solid {tokens['border_col']};
        background: {tokens['panel_bg']};
        border-radius: 8px;
        overflow-x: auto;
        overflow-y: auto;
        max-height: 480px;
        margin: 0.75rem 0;
        position: relative;
    }}
    .custom-table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 0.8rem;
    }}
    .custom-table th {{
        background: {tokens['table_th']};
        color: {tokens['fg_app']};
        font-weight: 700;
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.4px;
        padding: 0.65rem 0.85rem;
        border-bottom: 2px solid {tokens['border_col']};
        text-align: left;
        position: sticky;
        top: 0;
        z-index: 10;
        box-shadow: 0 1px 3px rgba(0,0,0,0.15);
    }}
    .custom-table td {{
        padding: 0.55rem 0.85rem;
        border-bottom: 1px solid {tokens['border_col']};
        color: {tokens['table_td']};
        vertical-align: middle;
    }}
    .custom-table tr:last-child td {{
        border-bottom: none;
    }}
    .custom-table tr:hover td {{
        background: {tokens['hover_bg']};
    }}

    /* Clean Button System - No double borders */
    div.stButton > button {{
        width: 100%;
        height: 42px;
        border-radius: 8px !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
        padding: 0 1.1rem !important;
        transition: all 0.15s ease-in-out !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        gap: 0.5rem !important;
        cursor: pointer !important;
        background-color: {tokens['panel_bg']} !important;
        color: {tokens['fg_app']} !important;
        border: 1px solid {tokens['border_col']} !important;
        box-shadow: none !important;
        outline: none !important;
    }}
    div.stButton > button:hover {{
        border-color: {tokens['accent']} !important;
        color: {tokens['accent']} !important;
        background-color: {tokens['hover_bg']} !important;
        transform: translateY(-1px);
    }}
    div.stButton > button:active {{
        transform: translateY(0);
    }}

    /* Primary Button */
    div.stButton > button[kind="primary"] {{
        background-color: {tokens['btn_pri_bg']} !important;
        color: {tokens['btn_pri_fg']} !important;
        border: 1px solid {tokens['btn_pri_bg']} !important;
        font-weight: 700 !important;
    }}
    div.stButton > button[kind="primary"] p,
    div.stButton > button[kind="primary"] span {{
        color: {tokens['btn_pri_fg']} !important;
        font-weight: 700 !important;
    }}
    div.stButton > button[kind="primary"]:hover {{
        background-color: {tokens['accent_hover']} !important;
        border-color: {tokens['accent_hover']} !important;
        color: {tokens['btn_pri_fg']} !important;
        box-shadow: 0 4px 12px rgba(20, 184, 166, 0.25) !important;
    }}

    /* Download Button Full Width & Clean Border */
    div.stDownloadButton > button {{
        width: 100% !important;
        height: 42px !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
        padding: 0 1.1rem !important;
        background-color: {tokens['panel_bg']} !important;
        color: {tokens['fg_app']} !important;
        border: 1px solid {tokens['border_col']} !important;
        transition: all 0.15s ease !important;
        box-shadow: none !important;
    }}
    div.stDownloadButton > button:hover {{
        border-color: {tokens['accent']} !important;
        color: {tokens['accent']} !important;
        background-color: {tokens['hover_bg']} !important;
    }}

    /* Remove nested wrapper margins */
    div.stButton > button > div,
    div.stDownloadButton > button > div {{
        border: none !important;
        padding: 0 !important;
        margin: 0 !important;
        background: transparent !important;
    }}

    /* Video player container styling */
    .video-preview-wrapper {{
        border: 1px solid {tokens['border_col']};
        border-radius: 8px;
        overflow: hidden;
        background: #000000;
        max-height: 420px;
        display: flex;
        align-items: center;
        justify-content: center;
    }}
    .video-preview-wrapper video {{
        max-height: 420px;
        width: 100%;
        object-fit: contain;
    }}

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {{
        background-color: {tokens['panel_bg']} !important;
        border-right: 1px solid {tokens['border_col']} !important;
    }}
    .sidebar-brand {{
        padding: 0.6rem 0.2rem 1rem 0.2rem;
        border-bottom: 1px solid {tokens['border_col']};
        margin-bottom: 1rem;
    }}
    .sidebar-brand-title {{
        font-size: 0.95rem;
        font-weight: 800;
        letter-spacing: -0.01em;
        color: {tokens['fg_app']};
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }}
    .sidebar-brand-sub {{
        font-size: 0.72rem;
        color: {tokens['sub_fg']};
        margin-top: 0.2rem;
    }}

    /* Form inputs */
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] {{
        background-color: {tokens['panel_bg']} !important;
        border: 1px solid {tokens['border_col']} !important;
        border-radius: 6px !important;
    }}
    div[data-baseweb="select"]:hover > div,
    div[data-baseweb="input"]:hover {{
        border-color: {tokens['accent']} !important;
    }}

    /* Chips & Action links */
    .chip {{
        display: inline-flex;
        align-items: center;
        font-size: 0.72rem;
        font-weight: 600;
        font-family: 'JetBrains Mono', monospace;
        padding: 0.15rem 0.5rem;
        border-radius: 4px;
        background: {tokens['card_bg']};
        color: {tokens['sub_fg']};
        border: 1px solid {tokens['border_col']};
    }}
    .action-link {{
        color: {tokens['accent']};
        text-decoration: none;
        font-weight: 600;
        font-size: 0.78rem;
        display: inline-flex;
        align-items: center;
        gap: 0.25rem;
    }}
    .action-link:hover {{
        text-decoration: underline;
    }}

    /* Key takeaway callout card */
    .callout-card {{
        background: {tokens['accent_subtle']};
        border-left: 4px solid {tokens['accent']};
        border-radius: 0 8px 8px 0;
        padding: 0.85rem 1.15rem;
        margin: 1rem 0;
    }}
    .callout-title {{
        font-weight: 700;
        font-size: 0.85rem;
        color: {tokens['fg_app']};
        display: flex;
        align-items: center;
        gap: 0.4rem;
        margin-bottom: 0.3rem;
    }}
    .callout-body {{
        font-size: 0.8rem;
        color: {tokens['sub_fg']};
        line-height: 1.45;
    }}

    /* Clean spacing */
    .block-container {{
        padding-top: 1.2rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1400px !important;
    }}
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    header {{visibility: hidden;}}
</style>
"""


def render_status_badge(status: str) -> str:
    st_val = str(status).upper().strip()
    cls_name = f"status-{st_val}"
    if st_val not in ["LOW", "MEDIUM", "HIGH", "CRITICAL", "DANGER", "MATCH", "MISMATCH"]:
        cls_name = "status-DEFAULT"
    return f'<span class="status-pill {cls_name}">{st_val}</span>'


def render_header(title: str, subtitle: str, badge_text: str = "PHASE 2 COMPLETED") -> str:
    return f"""
    <div class="header-box">
        <div class="header-text-container">
            <h1 class="header-title">{title}</h1>
            <div class="header-sub">{subtitle}</div>
        </div>
        <div class="header-badge">
            <span class="badge-dot"></span>
            {badge_text}
        </div>
    </div>
    """
