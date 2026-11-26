"""
Predictive Modeling for Crowd Flow Analysis and Congestion Detection in Large Public Gatherings
Interactive Streamlit Application
"""

import os
import sys
import glob
import json
import time
import subprocess
import re
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import altair as alt
import cv2

# Global Design System
from styles import get_theme_tokens, get_custom_css, render_status_badge, render_header

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Crowd Flow Analysis & Congestion Prediction",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).parent.resolve()
PHASE1_DIR = BASE_DIR / "output" / "phase1_processed"
if not PHASE1_DIR.exists() and (BASE_DIR / "sample_data" / "phase1_processed").exists():
    PHASE1_DIR = BASE_DIR / "sample_data" / "phase1_processed"

PHASE2_DIR = BASE_DIR / "output" / "phase2_training"
if not PHASE2_DIR.exists() and (BASE_DIR / "sample_data" / "phase2_training").exists():
    PHASE2_DIR = BASE_DIR / "sample_data" / "phase2_training"

# Check if opened in dedicated browser tab to inspect specific CSV
query_params = st.query_params
if "view_csv" in query_params:
    rel_path = query_params["view_csv"]
    target_csv_file = BASE_DIR / rel_path
    
    st.markdown(f"### Data Inspection: `{target_csv_file.name}`")
    st.caption(f"Path: `{target_csv_file.name}`")
    
    if target_csv_file.exists() and target_csv_file.suffix.lower() == ".csv":
        try:
            df_standalone = pd.read_csv(target_csv_file)
            st.markdown(f"**Total Records:** {len(df_standalone)} rows | **Columns:** {len(df_standalone.columns)}")
            st.dataframe(df_standalone, width="stretch", hide_index=True)
            
            st.download_button(
                label="📥 Download CSV File",
                data=df_standalone.to_csv(index=False).encode('utf-8'),
                file_name=target_csv_file.name,
                mime="text/csv"
            )
        except Exception as e:
            st.error(f"Error reading CSV: {e}")
    else:
        st.error(f"File not found: {rel_path}")
    st.stop()


# ==========================================
# CACHED DATA & INFERENCE LOADERS
# ==========================================
def ensure_web_playable_mp4(video_path: Path) -> Path:
    """Ensure video is encoded in H.264 (avc1) for reliable browser playback."""
    import shutil
    if not video_path.exists():
        return video_path
    
    web_version = video_path.parent / f"{video_path.stem}_web.mp4"
    if web_version.exists() and web_version.stat().st_size > 0:
        return web_version
        
    if not shutil.which("ffmpeg"):
        return video_path
        
    try:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name", "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)],
            capture_output=True, text=True, timeout=5
        )
        codec = probe.stdout.strip().lower()
        if codec and codec != "h264":
            conv_cmd = [
                "ffmpeg", "-y",
                "-i", str(video_path),
                "-vcodec", "libx264",
                "-crf", "24",
                "-preset", "ultrafast",
                "-pix_fmt", "yuv420p",
                str(web_version)
            ]
            subprocess.run(conv_cmd, capture_output=True, timeout=60)
            if web_version.exists() and web_version.stat().st_size > 0:
                return web_version
    except Exception:
        pass
    return video_path


@st.cache_data
def get_processed_videos():
    search_dirs = [
        BASE_DIR / "sample_data" / "phase1_processed",
        BASE_DIR / "output" / "phase1_processed",
    ]
    result = {}
    for pdir in search_dirs:
        if not pdir.exists():
            continue
        try:
            video_folders = [f for f in pdir.iterdir() if f.is_dir() and not f.name.startswith(".")]
            for folder in video_folders:
                csv_file = folder / "zone_time_series.csv"
                all_mp4s = list(folder.glob("*.mp4"))
                
                # Filter down to exactly the 2 primary project outputs:
                # 1. Detection result: *_result.mp4
                # 2. Prediction overlay: *_with_predictions.mp4 (or its web transcoded counterpart)
                # Ignore temporary test files like test_out.mp4 or repeated *_web_web.mp4
                result_vid = None
                pred_vid = None

                for v in all_mp4s:
                    vstem = v.stem.lower()
                    if vstem.startswith("test_") or "test_out" in vstem or vstem.endswith("_web_web") or vstem.endswith("_web_web_web"):
                        continue
                    if "_result" in vstem:
                        result_vid = v
                    elif "_with_predictions" in vstem:
                        # Prefer _web version if present, else original
                        if "_web" in vstem or pred_vid is None:
                            pred_vid = v

                curated_videos = []
                if result_vid:
                    curated_videos.append(result_vid)
                if pred_vid and pred_vid != result_vid:
                    curated_videos.append(pred_vid)

                # Fallback: if naming convention differs, take at most 2 valid non-test mp4s
                if not curated_videos:
                    valid_mp4s = [
                        v for v in all_mp4s 
                        if not v.name.startswith("test_") and not v.stem.endswith("_web_web")
                    ]
                    curated_videos = valid_mp4s[:2]

                if folder.name not in result:
                    if csv_file.exists() or curated_videos:
                        result[folder.name] = {
                            "folder": folder,
                            "csv": csv_file if csv_file.exists() else None,
                            "videos": curated_videos
                        }
                else:
                    existing_names = {v.name for v in result[folder.name]["videos"]}
                    for v in curated_videos:
                        if v.name not in existing_names:
                            result[folder.name]["videos"].append(v)
                    # Limit to max 2 videos per folder
                    result[folder.name]["videos"] = result[folder.name]["videos"][:2]
                    if result[folder.name]["csv"] is None and csv_file.exists():
                        result[folder.name]["csv"] = csv_file
        except Exception:
            pass
    return result


@st.cache_data
def load_zone_timeseries(csv_path: str):
    try:
        p = Path(csv_path)
        if p.exists():
            return pd.read_csv(p)
    except Exception as e:
        st.warning(f"Could not load time-series: {e}")
    return pd.DataFrame()


@st.cache_data
def load_all_predictions():
    search_dirs = [
        BASE_DIR / "output" / "phase2_training",
        BASE_DIR / "sample_data" / "phase2_training"
    ]
    for pdir in search_dirs:
        p1 = pdir / "phase2_comprehensive_predictions" / "phase2_lstm_inference_predictions.csv"
        if p1.exists():
            try:
                return pd.read_csv(p1)
            except Exception:
                pass
        p2 = pdir / "phase2_comprehensive_predictions" / "comprehensive_predictions.csv"
        if p2.exists():
            try:
                return pd.read_csv(p2)
            except Exception:
                pass
    return None


# Helper for Delta coloring
def render_delta_badge(delta: float) -> str:
    sign = "+" if delta > 0 else ""
    color = "#34D399" if abs(delta) < 0.5 else ("#FBBF24" if abs(delta) < 1.5 else "#F87171")
    return f'<span style="font-family:\'JetBrains Mono\', monospace; font-weight:700; color:{color};">{sign}{delta:.2f}</span>'


# ==========================================
# SIDEBAR: BRAND, NAVIGATION & CONTROLS
# ==========================================
video_dict = get_processed_videos()

with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <div class="sidebar-brand-title">
            <span style="font-size:1.3rem;">⚡</span> SUPERVISION AI
        </div>
        <div class="sidebar-brand-sub">Crowd Flow & Congestion Prediction</div>
    </div>
    """, unsafe_allow_html=True)

    nav_labels_map = {
        "Project Overview & Home": "🏠 Home · Overview",
        "Step 1: Run Detection & Live Preview": "1 · Detection & Live Stream",
        "Step 2: Inspect Saved Processed Videos": "2 · Output Videos & Artifacts",
        "Step 3: Compare Model Predictions vs Actual": "3 · Predictions vs Actual",
        "Step 4: Full CSV Data & Metrics Inspection": "4 · CSV Data Explorer",
        "Step 5: Model Architecture Comparison & Benchmark": "5 · Model Benchmark Lab"
    }
    nav_labels_inv = {v: k for k, v in nav_labels_map.items()}

    if "flow_step" not in st.session_state:
        st.session_state["flow_step"] = "Project Overview & Home"

    current_label = nav_labels_map.get(st.session_state["flow_step"], "🏠 Home · Overview")
    
    st.markdown("**MODULE NAVIGATION**")
    selected_nav_label = st.radio(
        "Navigation",
        options=list(nav_labels_map.values()),
        index=list(nav_labels_map.values()).index(current_label),
        label_visibility="collapsed",
        key="nav_selection_radio"
    )
    
    flow_step = nav_labels_inv[selected_nav_label]
    st.session_state["flow_step"] = flow_step

    st.markdown("<div style='margin-top: 2rem;'></div>", unsafe_allow_html=True)
    st.markdown("---")
    
    # Theme control
    if "theme_mode_dark" not in st.session_state:
        st.session_state["theme_mode_dark"] = True

    is_dark = st.toggle("🌙 Dark Mode", value=st.session_state["theme_mode_dark"], help="Toggle between Dark and Light mode")
    st.session_state["theme_mode_dark"] = is_dark

    tokens = get_theme_tokens(is_dark)

# Inject dynamic CSS design tokens
st.markdown(get_custom_css(is_dark), unsafe_allow_html=True)


# ==========================================
# HOME: PROJECT OVERVIEW & QUICK GUIDE
# ==========================================
if flow_step == "Project Overview & Home":
    st.markdown(
        render_header(
            "Predictive Modeling for Crowd Flow Analysis and Congestion Detection",
            "Final Year Computer Science Engineering Project | Spatio-Temporal Deep Learning System",
            "PHASE 2 COMPLETED"
        ),
        unsafe_allow_html=True
    )

    # Key KPI cards with equal heights
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""
        <div class="metric-panel">
            <div class="metric-lbl">Perception Engine</div>
            <div class="metric-val" style="font-size:1.15rem;">YOLOv8 + ByteTrack</div>
            <div class="metric-foot">Multi-Object Tracking + Track IDs</div>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div class="metric-panel">
            <div class="metric-lbl">Motion Modeling</div>
            <div class="metric-val" style="font-size:1.15rem;">Lucas-Kanade Flow</div>
            <div class="metric-foot">Dense Optical Flow Vectors</div>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
        <div class="metric-panel">
            <div class="metric-lbl">Forecasting Core</div>
            <div class="metric-val" style="font-size:1.15rem;">Attention-LSTM</div>
            <div class="metric-foot">8s Lookback to +3s Horizon</div>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        st.markdown(f"""
        <div class="metric-panel">
            <div class="metric-lbl">Validation Accuracy</div>
            <div class="metric-val" style="color:{tokens['accent']}; font-size:1.3rem;">95.94%</div>
            <div class="metric-foot">Tested on Multi-Source Feeds</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### System Architecture & Pipeline")
    st.markdown("""
    This project addresses the critical limitation of conventional surveillance systems, which are purely **reactive** (alerting authorities only after dangerous density accumulation or stampedes occur). 
    Our system converts unstructured public gathering CCTV video into a **proactive spatio-temporal predictive pipeline**:
    """)

    col_arch1, col_arch2, col_arch3 = st.columns(3)
    with col_arch1:
        st.markdown(f"""
        <div class="step-card">
            <div class="step-num">P1</div>
            <div class="step-title">Phase 1: Spatial Flow Extraction</div>
            <div class="step-desc">
                • <strong>Person Detection:</strong> YOLOv8 extracts bounding boxes for all attendees.<br>
                • <strong>Trajectory Tracking:</strong> ByteTrack maintains continuous track IDs across occlusions.<br>
                • <strong>Optical Flow:</strong> Dense Lucas-Kanade computes frame-by-frame velocity vectors.<br>
                • <strong>Spatial Discretization:</strong> Scene is partitioned into a 3x3 grid (9 spatial zones).
            </div>
        </div>
        """, unsafe_allow_html=True)
    with col_arch2:
        st.markdown(f"""
        <div class="step-card">
            <div class="step-num">P2</div>
            <div class="step-title">Phase 2: Predictive Sequence Modeling</div>
            <div class="step-desc">
                • <strong>Feature Space:</strong> 13 spatio-temporal features per zone per time window.<br>
                • <strong>Temporal Lookback:</strong> Models an 8-second sequential history window.<br>
                • <strong>Self-Attention Layer:</strong> Dynamically weights preceding inflow and velocity drop moments.<br>
                • <strong>Multi-Step Horizon:</strong> Predicts crowd count and risk state at t+1s, t+2s, and t+3s ahead.
            </div>
        </div>
        """, unsafe_allow_html=True)
    with col_arch3:
        st.markdown(f"""
        <div class="step-card">
            <div class="step-num">P3</div>
            <div class="step-title">Phase 3: Decision Support & Alerts</div>
            <div class="step-desc">
                • <strong>Congestion Index (CHI):</strong> Fuses density ratio, velocity stagnation, and net inflow.<br>
                • <strong>Hazard Levels:</strong> 4 operational states (LOW, MEDIUM, HIGH, CRITICAL).<br>
                • <strong>Early Warning Window:</strong> Triggers preventative rerouting alerts 3 to 8 seconds in advance.<br>
                • <strong>Edge Ready:</strong> Runs with sub-millisecond neural inference.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='margin-top:1.5rem;'></div>", unsafe_allow_html=True)
    st.markdown("### Interactive Platform User Guide")
    st.caption("Structured walkthrough for exhibition and panel reviews:")

    # Sequential 1 to 5 numbered cards in proper reading order
    u1, u2, u3, u4, u5 = st.columns(5)
    with u1:
        st.markdown("""
        <div class="step-card">
            <div class="step-num">1</div>
            <div class="step-title">Run Detection</div>
            <div class="step-desc">Select or upload a video and run the YOLOv8 + ByteTrack pipeline with custom parameters.</div>
        </div>
        """, unsafe_allow_html=True)
    with u2:
        st.markdown("""
        <div class="step-card">
            <div class="step-num">2</div>
            <div class="step-title">Output Videos</div>
            <div class="step-desc">Inspect rendered bounding boxes, optical flow trails, and download saved CSV artifacts.</div>
        </div>
        """, unsafe_allow_html=True)
    with u3:
        st.markdown("""
        <div class="step-card">
            <div class="step-num">3</div>
            <div class="step-title">Predictions vs Actual</div>
            <div class="step-desc">Compare LSTM future predictions against ground-truth with parity plots and delta metrics.</div>
        </div>
        """, unsafe_allow_html=True)
    with u4:
        st.markdown("""
        <div class="step-card">
            <div class="step-num">4</div>
            <div class="step-title">CSV Explorer</div>
            <div class="step-desc">Filter, search, inspect, and export clean time-series datasets and raw tracking records.</div>
        </div>
        """, unsafe_allow_html=True)
    with u5:
        st.markdown("""
        <div class="step-card">
            <div class="step-num">5</div>
            <div class="step-title">Model Benchmark</div>
            <div class="step-desc">Review empirical evaluation comparing Attention-LSTM against linear, ensemble, and baseline models.</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='margin-top:1.5rem;'></div>", unsafe_allow_html=True)
    st.markdown("### Quick Navigation:")
    b1, b2, b3, b4 = st.columns(4)
    with b1:
        if st.button("🚀 Launch Detection Runner (Step 1)"):
            st.session_state["flow_step"] = "Step 1: Run Detection & Live Preview"
            st.rerun()
    with b2:
        if st.button("🎥 View Processed Videos (Step 2)"):
            st.session_state["flow_step"] = "Step 2: Inspect Saved Processed Videos"
            st.rerun()
    with b3:
        if st.button("📊 Compare Predictions (Step 3)"):
            st.session_state["flow_step"] = "Step 3: Compare Model Predictions vs Actual"
            st.rerun()
    with b4:
        if st.button("🏆 Model Leaderboard (Step 5)"):
            st.session_state["flow_step"] = "Step 5: Model Architecture Comparison & Benchmark"
            st.rerun()


# ==========================================
# STEP 1: RUN DETECTION & LIVE PREVIEW
# ==========================================
elif flow_step == "Step 1: Run Detection & Live Preview":
    st.markdown(
        render_header(
            "Step 1: Person Detection, ByteTrack & Optical Flow Execution",
            "Run detect_people.py with custom CLI flags and preview the live video stream.",
            "CLI ENGINE READY"
        ),
        unsafe_allow_html=True
    )

    with st.expander("⚙️ Advanced Detector Parameters", expanded=False):
        col_c1, col_c2, col_c3, col_c4 = st.columns(4)
        with col_c1:
            model_name = st.selectbox("YOLO Weights:", ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolo11n.pt", "yolo11x.pt"], index=0, help="yolov8n is optimized for cloud RAM limits.")
        with col_c2:
            conf_val = st.number_input("Confidence:", min_value=0.05, max_value=0.90, value=0.20, step=0.05)
        with col_c3:
            imgsz_val = st.number_input("Input Size (px):", min_value=320, max_value=1920, value=640, step=64, help="640px is recommended for cloud memory efficiency.")
        with col_c4:
            flow_int = st.number_input("Optical Flow Interval:", min_value=1, max_value=30, value=5, step=1)

    if 'model_name' not in locals():
        model_name = "yolov8n.pt"
        conf_val = 0.20
        imgsz_val = 640
        flow_int = 5

    # Side-by-side Layout: Left = Video Preview, Right = Input Controls & Start Button
    left_col, right_col = st.columns([1.1, 0.9])

    target_video = ""
    has_gui = bool(os.environ.get("DISPLAY"))

    with right_col:
        st.markdown("##### Video Input Source")
        source_mode = st.radio("Input Method:", ["Choose Existing Dataset Feed", "Upload New Video (Drag & Drop)"], horizontal=True)

        if source_mode == "Upload New Video (Drag & Drop)":
            uploaded_file = st.file_uploader("Browse or drop video (.mp4, .avi, .mov):", type=["mp4", "avi", "mov"])
            if uploaded_file is not None:
                upload_dir = BASE_DIR / "uploads"
                upload_dir.mkdir(exist_ok=True)
                save_path = upload_dir / uploaded_file.name
                with open(save_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                target_video = str(save_path.resolve())
                st.caption(f"File uploaded: `{uploaded_file.name}` ({uploaded_file.size / (1024*1024):.2f} MB)")
            show_desktop = st.checkbox("Enable Live Display Window", value=has_gui, help="Streams live OpenCV visualizer (local desktop only).")
            if not has_gui:
                st.caption("ℹ️ Cloud server: runs headless and generates result video + CSVs.")
        else:
            local_sample_video = BASE_DIR / "sample_data" / "6387-191695740.mp4"
            local_bhard_video = Path("/Users/abhisekh/Desktop/bhard/Video/Dataset/Videos/6387-191695740.mp4")
            video_options_map = {}
            
            if local_sample_video.exists():
                video_options_map["6387-191695740.mp4 (Default Review Dataset)"] = str(local_sample_video)
            elif local_bhard_video.exists():
                video_options_map["6387-191695740.mp4 (Default Review Dataset)"] = str(local_bhard_video)

            for name, info in video_dict.items():
                for vfile in info["videos"]:
                    clean_label = vfile.name
                    if clean_label not in video_options_map:
                        video_options_map[clean_label] = str(vfile.resolve())
            for p in BASE_DIR.glob("*.mp4"):
                if p.name not in video_options_map:
                    video_options_map[p.name] = str(p.resolve())

            if video_options_map:
                selected_video_label = st.selectbox(
                    "Select Target Surveillance Feed:", 
                    list(video_options_map.keys()),
                    index=0
                )
                target_video = video_options_map[selected_video_label]
            else:
                st.warning("No video feeds found in workspace.")
                target_video = ""

            show_desktop = st.checkbox("Enable Live Display Window", value=has_gui, help="Streams live OpenCV visualizer (local desktop only).")
            if not has_gui:
                st.caption("ℹ️ Cloud server: runs headless and generates result video + CSVs.")

        st.markdown("<div style='margin-top:0.75rem;'></div>", unsafe_allow_html=True)
        start_pipeline = st.button("START DETECTION PIPELINE", type="primary")
        if st.button("⚡ EXPLORE PRE-COMPUTED DEMO DATA", help="Instant switch to Step 2 with 0MB additional memory"):
            st.session_state["flow_step"] = "Step 2: Inspect Saved Processed Videos"
            st.rerun()

        st.caption("ℹ️ Memory Safe: Configured with `yolov8n` @ 640px and single-thread execution.")

    with left_col:
        st.markdown("##### Video Stream Preview")
        if target_video and Path(target_video).exists():
            try:
                with open(target_video, "rb") as fv:
                    raw_bytes = fv.read()
                st.video(raw_bytes, format="video/mp4")
            except Exception as e:
                st.video(str(target_video))
            st.caption(f"Loaded: `{Path(target_video).name}`")
        else:
            st.markdown(f"""
            <div class="video-preview-wrapper" style="height:340px; color:{tokens['sub_fg']}; display:flex; flex-direction:column; align-items:center; justify-content:center;">
                <span style="font-size:2rem; margin-bottom:0.5rem;">📹</span>
                <div>Select a video feed to preview</div>
            </div>
            """, unsafe_allow_html=True)

    if start_pipeline:
        if not target_video or not Path(target_video).exists():
            st.error("Please specify a valid existing MP4 video file.")
        else:
            vname = Path(target_video).stem
            out_dir = PHASE1_DIR / vname
            out_dir.mkdir(parents=True, exist_ok=True)
            out_vid = str(out_dir / f"{vname}_result.mp4")

            cmd_exec = [
                sys.executable, "-u", "detect_people.py",
                target_video,
                out_vid,
                "3",
                "--model", model_name,
                "--conf", str(conf_val),
                "--imgsz", str(int(imgsz_val)),
                "--flow-interval", str(int(flow_int)),
            ]
            if not show_desktop or not has_gui:
                cmd_exec.append("--no-preview")

            logs = []
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["OMP_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["VECLIB_MAXIMUM_THREADS"] = "1"
            env["NUMEXPR_NUM_THREADS"] = "1"
            
            with st.status("Executing detection pipeline...", expanded=True) as status:
                log_area = st.empty()
                prog_bar = st.progress(0, text="Initializing YOLOv8 and ByteTrack...")
                try:
                    proc = subprocess.Popen(
                        cmd_exec,
                        cwd=str(BASE_DIR),
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        env=env,
                        text=True,
                        bufsize=1,
                    )

                    if proc.stdout:
                        for line in proc.stdout:
                            logs.append(line)
                            recent = "".join(logs[-25:])
                            log_area.code(recent, language="text")
                            
                            # Parse progress percentage if available
                            m = re.search(r"\[(\d+)/(\d+)\]", line)
                            if m:
                                cur, total = int(m.group(1)), int(m.group(2))
                                if total > 0:
                                    prog_bar.progress(min(1.0, cur / total), text=f"Processing frame {cur}/{total}...")

                    proc.wait()

                    if proc.returncode == 0:
                        prog_bar.progress(1.0, text="Pipeline execution complete!")
                        status.update(label="Detection pipeline completed successfully!", state="complete", expanded=False)
                        st.session_state["last_processed_folder"] = out_dir.name
                        st.toast(f"Detection finished! Results saved to {out_dir.name}/", icon="✅")
                        st.success(f"Processing complete! Results saved in: `{out_dir.name}/`")
                        st.markdown(f"Generated CSVs: `zone_time_series.csv`, `tracked_detections.csv`, `flow_vectors.csv`")
                        with st.expander("View Full Execution Log", expanded=False):
                            st.code("".join(logs) if logs else "No output captured.", language="text")
                        st.cache_data.clear()
                        # Direct button to jump to Step 2 with this newly generated output
                        if st.button("👀 View This Result in Step 2 Now", type="primary"):
                            st.session_state["flow_step"] = "Step 2: Inspect Saved Processed Videos"
                            st.rerun()
                    else:
                        status.update(label="Pipeline failed!", state="error", expanded=True)
                        st.error(f"Process terminated with exit code {proc.returncode}.")
                        with st.expander("View Full Execution Error Log", expanded=True):
                            st.code("".join(logs) if logs else "No output captured.", language="text")
                except Exception as e:
                    status.update(label="Pipeline error!", state="error")
                    st.error(f"Execution Error: {e}")


# ==========================================
# STEP 2: INSPECT SAVED PROCESSED VIDEOS
# ==========================================
elif flow_step == "Step 2: Inspect Saved Processed Videos":
    st.markdown(
        render_header(
            "Step 2: Processed Video Output Viewer",
            "View videos saved in output/phase1_processed/ with detection and flow overlays.",
            f"SAVED DATASETS ({len(video_dict)})"
        ),
        unsafe_allow_html=True
    )

    if not video_dict:
        st.warning("No processed video outputs found in output/phase1_processed/.")
    else:
        # Pre-select last processed video folder if available in session state
        default_idx = 0
        folder_list = list(video_dict.keys())
        if "last_processed_folder" in st.session_state and st.session_state["last_processed_folder"] in folder_list:
            default_idx = folder_list.index(st.session_state["last_processed_folder"])

        chosen_folder_name = st.selectbox("Select Processed Folder:", folder_list, index=default_idx)
        folder_info = video_dict[chosen_folder_name]
        
        # Sort so that result and prediction videos appear first
        available_mp4s = sorted(
            folder_info["videos"],
            key=lambda x: (0 if "result" in x.name else (1 if "prediction" in x.name else 2), x.name)
        )
        if available_mp4s:
            col_v1, col_v2 = st.columns([1.3, 1.1])
            with col_v1:
                selected_mp4 = st.selectbox("Select Video File to Play:", [v.name for v in available_mp4s])
                mp4_file = next(v for v in available_mp4s if v.name == selected_mp4)
                playable_path = ensure_web_playable_mp4(mp4_file)
                
                try:
                    with open(playable_path, "rb") as vf:
                        vbytes = vf.read()
                    st.video(vbytes, format="video/mp4")
                    st.download_button(
                        label=f"📥 Download {selected_mp4}",
                        data=vbytes,
                        file_name=selected_mp4,
                        mime="video/mp4",
                    )
                except Exception as vid_err:
                    try:
                        st.video(str(playable_path))
                    except Exception as fallback_err:
                        st.error(f"Error loading video: {fallback_err}")
                    
            with col_v2:
                st.markdown("##### Folder Artifacts & Data Files")
                all_files = sorted(list(folder_info["folder"].iterdir()))
                artifact_rows = []
                for f in all_files:
                    if not f.name.startswith("."):
                        size_mb = f.stat().st_size / (1024 * 1024)
                        rel_path = f.relative_to(BASE_DIR)
                        
                        # Category badge
                        if f.suffix.lower() == ".csv":
                            cat_badge = '<span class="chip" style="color:#38BDF8;">CSV DATA</span>'
                            action_html = f'<a href="?view_csv={rel_path}" target="_blank" class="action-link">Open in New Tab ↗</a>'
                        elif f.suffix.lower() in [".mp4", ".mov", ".avi"]:
                            cat_badge = '<span class="chip" style="color:#A78BFA;">VIDEO</span>'
                            action_html = f'<span class="chip" style="color:{tokens["accent"]};">Ready to Play</span>'
                        else:
                            cat_badge = '<span class="chip">META</span>'
                            action_html = f'<span style="color:{tokens["sub_fg"]}; font-size:0.75rem;">Artifact</span>'
                        
                        artifact_rows.append(
                            f"<tr>"
                            f"<td style='max-width:200px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;' title='{f.name}'><strong>{f.name}</strong></td>"
                            f"<td>{cat_badge}</td>"
                            f"<td style='white-space:nowrap; font-family:\"JetBrains Mono\", monospace;'>{size_mb:.2f} MB</td>"
                            f"<td>{action_html}</td>"
                            f"</tr>"
                        )
                
                st.markdown(f"""
                <div class="custom-table-wrap">
                    <table class="custom-table">
                        <thead>
                            <tr>
                                <th>Filename</th>
                                <th>Type</th>
                                <th>Size</th>
                                <th>Action</th>
                            </tr>
                        </thead>
                        <tbody>
                            {"".join(artifact_rows)}
                        </tbody>
                    </table>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No .mp4 video files found inside this output folder.")


# ==========================================
# STEP 3: COMPARE PREDICTIONS VS ACTUAL
# ==========================================
elif flow_step == "Step 3: Compare Model Predictions vs Actual":
    st.markdown(
        render_header(
            "Step 3: Phase 2 Model Prediction vs. Ground Truth Comparison",
            "Inspect actual future crowd count vs LSTM predicted future crowd count (+1s, +2s, +3s).",
            "PREDICTION BENCHMARK"
        ),
        unsafe_allow_html=True
    )

    df_preds = load_all_predictions()
    
    if df_preds is None or df_preds.empty:
        st.warning("No comprehensive prediction files found in output/phase2_training/. Run phase2_lstm_infer.py to generate them.")
        if st.button("Generate Phase 2 Predictions Now"):
            cmd = [
                sys.executable, "phase2_lstm_infer.py",
                "--checkpoint", "output/phase2_training/phase2_lstm_multidata_retrained/phase2_lstm_checkpoint.pt",
                "--input-root", "output/phase1_processed",
                "--output-dir", "output/phase2_training/phase2_comprehensive_predictions"
            ]
            res = subprocess.run(cmd, cwd=str(BASE_DIR), capture_output=True, text=True)
            if res.returncode == 0:
                st.success("Predictions generated! Please refresh.")
                st.cache_data.clear()
            else:
                st.error(f"Inference error: {res.stderr}")
    else:
        # Filter controls
        available_vids = df_preds["video_name"].unique().tolist()
        
        # Smart default for video: prioritize 6387-191695740 if present
        def_vid_idx = available_vids.index("6387-191695740") if "6387-191695740" in available_vids else 0

        col_f1, col_f2, col_f3, col_f4 = st.columns([1.4, 1.0, 1.0, 1.0])
        with col_f1:
            sel_vid = st.selectbox("Filter by Video Dataset:", available_vids, index=def_vid_idx)
        with col_f2:
            step_opts = sorted(df_preds["forecast_step"].unique().tolist())
            sel_step = st.selectbox("Forecast Horizon:", step_opts, format_func=lambda x: f"+{x} second(s) ahead")
        with col_f3:
            zone_opts = ["All Zones"] + sorted(df_preds["zone_number"].unique().tolist())
            sel_zone = st.selectbox("Zone Filter:", zone_opts, index=0)
        with col_f4:
            hide_zeros = st.checkbox("Hide All-Zero Rows", value=True, help="Hides sequences where both actual and predicted count are 0.0")

        filtered = df_preds[(df_preds["video_name"] == sel_vid) & (df_preds["forecast_step"] == sel_step)].copy()
        if sel_zone != "All Zones":
            filtered = filtered[filtered["zone_number"] == sel_zone]

        act_col = "actual_future_avg_people_count" if "actual_future_avg_people_count" in filtered.columns else "actual_people_count"
        pred_col = "predicted_future_avg_people_count" if "predicted_future_avg_people_count" in filtered.columns else "predicted_people_count"
        act_stat_col = "actual_future_congestion_status" if "actual_future_congestion_status" in filtered.columns else "actual_status"
        pred_stat_col = "predicted_future_congestion_status" if "predicted_future_congestion_status" in filtered.columns else "predicted_status"

        if hide_zeros and not filtered.empty:
            filtered = filtered[(filtered[act_col] > 0.0) | (filtered[pred_col] > 0.0)]

        mae = float(np.mean(np.abs(filtered[act_col] - filtered[pred_col]))) if not filtered.empty else 0.0
        acc = float(np.mean(filtered[act_stat_col] == filtered[pred_stat_col])) * 100.0 if not filtered.empty else 0.0

        # KPI Summary cards
        mk1, mk2, mk3, mk4 = st.columns(4)
        with mk1:
            st.markdown(f"""
            <div class="metric-panel">
                <div class="metric-lbl">Total Samples</div>
                <div class="metric-val">{len(filtered)}</div>
                <div class="metric-foot">Evaluated Sequences</div>
            </div>
            """, unsafe_allow_html=True)
        with mk2:
            st.markdown(f"""
            <div class="metric-panel">
                <div class="metric-lbl">Mean Absolute Error</div>
                <div class="metric-val" style="color:{tokens['accent']};">{mae:.3f}</div>
                <div class="metric-foot">People Count Deviation</div>
            </div>
            """, unsafe_allow_html=True)
        with mk3:
            st.markdown(f"""
            <div class="metric-panel">
                <div class="metric-lbl">Status Classification Accuracy</div>
                <div class="metric-val" style="color:#10B981;">{acc:.1f}%</div>
                <div class="metric-foot">Hazard Category Agreement</div>
            </div>
            """, unsafe_allow_html=True)
        with mk4:
            st.markdown(f"""
            <div class="metric-panel">
                <div class="metric-lbl">Prediction Horizon</div>
                <div class="metric-val">+{sel_step}s</div>
                <div class="metric-foot">Ahead of Real Time</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<div style='margin-top:1rem;'></div>", unsafe_allow_html=True)

        # Charts Above Table: Timeline + Parity Scatter
        if not filtered.empty:
            st.markdown("##### Prediction Performance Charts")
            c_ch1, c_ch2 = st.columns(2)
            
            with c_ch1:
                st.markdown("**Actual vs. Predicted Crowd Count Timeline**")
                # Time series chart
                chart_ts = alt.Chart(filtered.sort_values(by="target_second")).mark_line(point=True, strokeWidth=2).encode(
                    x=alt.X("target_second:Q", title="Video Timestamp (seconds)"),
                    y=alt.Y(f"{act_col}:Q", title="People Count"),
                    color=alt.value(tokens["accent"]),
                    tooltip=["target_second:Q", "zone_number:N", f"{act_col}:Q", f"{pred_col}:Q"]
                ).properties(height=260)
                
                chart_pred_ts = alt.Chart(filtered.sort_values(by="target_second")).mark_line(point=True, strokeWidth=2, strokeDash=[4, 4]).encode(
                    x=alt.X("target_second:Q"),
                    y=alt.Y(f"{pred_col}:Q"),
                    color=alt.value("#F59E0B"),
                    tooltip=["target_second:Q", "zone_number:N", f"{act_col}:Q", f"{pred_col}:Q"]
                )
                st.altair_chart(chart_ts + chart_pred_ts, width="stretch")
                st.caption(f"Solid Teal = Actual Count | Dashed Amber = Attention-LSTM Prediction (+{sel_step}s)")

            with c_ch2:
                st.markdown("**Parity Plot: Ground-Truth vs Model Output**")
                max_val = max(10, float(filtered[act_col].max()) if not filtered.empty else 10)
                scatter = alt.Chart(filtered).mark_circle(size=60, color=tokens["accent"], opacity=0.75).encode(
                    x=alt.X(f"{act_col}:Q", title="Actual Ground-Truth Count", scale=alt.Scale(domain=[0, max_val + 2])),
                    y=alt.Y(f"{pred_col}:Q", title="Predicted Future Count", scale=alt.Scale(domain=[0, max_val + 2])),
                    tooltip=["zone_number:N", "target_second:Q", f"{act_col}:Q", f"{pred_col}:Q"]
                ).properties(height=260)
                
                ref_line = alt.Chart(pd.DataFrame({'x': [0, max_val + 2], 'y': [0, max_val + 2]})).mark_line(
                    color=tokens["sub_fg"], strokeDash=[4, 4], strokeWidth=1.5
                ).encode(x='x:Q', y='y:Q')
                
                st.altair_chart(scatter + ref_line, width="stretch")
                st.caption("Dashed Line = 45° Ideal Prediction Parity")

        # Table Controls: Row count selector & scrolling
        st.markdown("<div style='margin-top:1.5rem;'></div>", unsafe_allow_html=True)
        
        tc1, tc2 = st.columns([1.5, 1.0])
        with tc1:
            st.markdown("##### Detailed Prediction vs Ground Truth Records")
        with tc2:
            view_mode = st.selectbox(
                "Display Mode:",
                ["Scrollable Window (All Records)", "Paginated (25 per page)"],
                index=0,
                key="pred_table_view_mode"
            )

        if view_mode == "Paginated (25 per page)":
            page_size = 25
            total_rows = len(filtered)
            total_pages = max(1, (total_rows + page_size - 1) // page_size)
            
            if "pred_page_num" not in st.session_state:
                st.session_state["pred_page_num"] = 1
                
            cur_page = min(st.session_state["pred_page_num"], total_pages)
            
            col_p1, col_p2, col_p3 = st.columns([1.5, 1.0, 1.5])
            with col_p2:
                st.caption(f"Showing page {cur_page} of {total_pages} ({total_rows} total rows)")
            with col_p1:
                if st.button("⬅️ Previous 25 Rows", disabled=(cur_page <= 1)):
                    st.session_state["pred_page_num"] = max(1, cur_page - 1)
                    st.rerun()
            with col_p3:
                if st.button("Next 25 Rows ➡️", disabled=(cur_page >= total_pages)):
                    st.session_state["pred_page_num"] = min(total_pages, cur_page + 1)
                    st.rerun()

            start_idx = (cur_page - 1) * page_size
            end_idx = start_idx + page_size
            page_slice = filtered.iloc[start_idx:end_idx]
        else:
            page_slice = filtered
            st.caption(f"Showing all {len(filtered)} records inside scrollable container with sticky header")

        table_rows = []
        for idx, row in page_slice.iterrows():
            z = int(row["zone_number"])
            in_end = row.get("input_end_sec", 0)
            target_sec = row.get("target_second", in_end + sel_step)
            act_p = row[act_col]
            pred_p = row[pred_col]
            diff = pred_p - act_p
            act_s = row[act_stat_col]
            pred_s = row[pred_stat_col]
            match_verdict = "MATCH" if act_s == pred_s else "MISMATCH"

            table_rows.append(
                f"<tr>"
                f"<td><strong>Zone {z}</strong></td>"
                f"<td>{in_end}s</td>"
                f"<td><strong>{target_sec}s</strong></td>"
                f"<td style='font-family:\"JetBrains Mono\", monospace;'>{act_p:.2f}</td>"
                f"<td style='font-family:\"JetBrains Mono\", monospace; font-weight:700;'>{pred_p:.2f}</td>"
                f"<td>{render_delta_badge(diff)}</td>"
                f"<td>{render_status_badge(act_s)}</td>"
                f"<td>{render_status_badge(pred_s)}</td>"
                f"<td>{render_status_badge(match_verdict)}</td>"
                f"</tr>"
            )

        st.markdown(f"""
        <div class="custom-table-wrap">
            <table class="custom-table">
                <thead>
                    <tr>
                        <th>Zone</th>
                        <th>Lookback End</th>
                        <th>Target Time</th>
                        <th>Actual Count</th>
                        <th>Predicted Count</th>
                        <th>Delta</th>
                        <th>Actual State</th>
                        <th>Predicted State</th>
                        <th>Verdict</th>
                    </tr>
                </thead>
                <tbody>
                    {"".join(table_rows)}
                </tbody>
            </table>
        </div>
        """, unsafe_allow_html=True)


# ==========================================
# STEP 4: FULL CSV DATA & METRICS INSPECTION
# ==========================================
elif flow_step == "Step 4: Full CSV Data & Metrics Inspection":
    st.markdown(
        render_header(
            "Step 4: Raw CSV Inspection & Multi-Model Evaluation",
            "Inspect exact CSV files from Phase 1 and Phase 2 training outputs.",
            "DATA EXPLORER"
        ),
        unsafe_allow_html=True
    )

    csv_category = st.radio("Select Output File Category:", ["Phase 1: Zone Time-Series CSVs", "Phase 2: Model Training Metrics JSON", "Phase 2: Comprehensive Predictions CSV"], horizontal=True)

    if csv_category == "Phase 1: Zone Time-Series CSVs":
        if not video_dict:
            st.warning("No processed folders found.")
        else:
            sel_f = st.selectbox("Choose Processed Video Folder:", list(video_dict.keys()))
            csv_f = video_dict[sel_f]["csv"]
            if csv_f is not None and csv_f.exists():
                df_csv = pd.read_csv(csv_f)
                
                # Show relative path only (no server paths)
                rel_display = csv_f.relative_to(BASE_DIR)
                
                # Chips for counts
                col_c1, col_c2, col_c3 = st.columns([1.5, 1.5, 1.0])
                with col_c1:
                    st.markdown(f"**File:** `{rel_display.name}`")
                    st.markdown(f'<span class="chip">Rows: {len(df_csv)}</span> <span class="chip">Cols: {len(df_csv.columns)}</span>', unsafe_allow_html=True)
                with col_c2:
                    search_term = st.text_input("🔍 Search table records:", "")
                with col_c3:
                    st.download_button(
                        "📥 Download CSV",
                        data=df_csv.to_csv(index=False).encode('utf-8'),
                        file_name=f"{sel_f}_zone_time_series.csv",
                        mime="text/csv",
                    )

                # Column selector
                all_cols = df_csv.columns.tolist()
                selected_cols = st.multiselect("Select Columns to Display:", all_cols, default=all_cols[:8])
                
                disp_df = df_csv[selected_cols] if selected_cols else df_csv
                if search_term:
                    disp_df = disp_df[disp_df.astype(str).apply(lambda row: row.str.contains(search_term, case=False).any(), axis=1)]

                st.dataframe(disp_df.round(2), width="stretch", hide_index=True)
            else:
                st.info("No zone_time_series.csv found in this folder.")

    elif csv_category == "Phase 2: Model Training Metrics JSON":
        metrics_files = list(PHASE2_DIR.glob("**/*metrics*.json"))
        if metrics_files:
            sel_m = st.selectbox("Select Metrics JSON File:", [str(p.relative_to(BASE_DIR)) for p in metrics_files])
            with open(BASE_DIR / sel_m) as mf:
                content = json.load(mf)
            st.json(content)
        else:
            st.info("No metrics JSON files found.")

    elif csv_category == "Phase 2: Comprehensive Predictions CSV":
        df_p = load_all_predictions()
        if df_p is not None and not df_p.empty:
            col_cp1, col_cp2 = st.columns([1.5, 1.0])
            with col_cp1:
                st.markdown(f"**Predictions Dataset:** `phase2_lstm_inference_predictions.csv`")
                st.markdown(f'<span class="chip">Total Supervised Records: {len(df_p)}</span> <span class="chip">Columns: {len(df_p.columns)}</span>', unsafe_allow_html=True)
            with col_cp2:
                st.download_button(
                    "📥 Download Predictions CSV",
                    data=df_p.to_csv(index=False).encode('utf-8'),
                    file_name="phase2_predictions.csv",
                    mime="text/csv"
                )

            # Search and column selector
            search_pred = st.text_input("🔍 Search predictions:", "")
            cols_to_show = st.multiselect("Displayed Columns:", df_p.columns.tolist(), default=df_p.columns.tolist())
            
            show_df = df_p[cols_to_show] if cols_to_show else df_p
            if search_pred:
                show_df = show_df[show_df.astype(str).apply(lambda row: row.str.contains(search_pred, case=False).any(), axis=1)]

            st.dataframe(show_df.round(2), width="stretch", hide_index=True)
        else:
            st.info("No predictions CSV found.")


# ==========================================
# STEP 5: MODEL ARCHITECTURE COMPARISON
# ==========================================
elif flow_step == "Step 5: Model Architecture Comparison & Benchmark":
    st.markdown(
        render_header(
            "Step 5: Machine Learning Model Comparison & Scientific Benchmark",
            "Empirical evaluation across linear, ensemble, and deep temporal sequence architectures.",
            "EVALUATION LAB"
        ),
        unsafe_allow_html=True
    )

    # Leaderboard Data
    models_data = [
        {"Model Architecture": "Attention-LSTM Neural Network", "Type": "Deep Recurrent + Attention", "MAE (Lower Better)": 0.3027, "RMSE": 0.5393, "Accuracy": "95.94%", "Inference Speed": "0.80 ms", "Status": "Recommended (Best Flow Learner)"},
        {"Model Architecture": "Super Ensemble (Ridge+GB+KNN)", "Type": "Stacked Ensemble", "MAE (Lower Better)": 0.3796, "RMSE": 0.6400, "Accuracy": "94.85%", "Inference Speed": "0.45 ms", "Status": "Competitive Baseline"},
        {"Model Architecture": "Gradient Boosting (Trees)", "Type": "Ensemble Decision Trees", "MAE (Lower Better)": 0.3899, "RMSE": 0.6732, "Accuracy": "94.04%", "Inference Speed": "0.32 ms", "Status": "Non-Linear Tabular Baseline"},
        {"Model Architecture": "Naive Persistence (Copy t to t+1)", "Type": "Zero-Learning Reference", "MAE (Lower Better)": 0.4417, "RMSE": 0.7871, "Accuracy": "95.04%", "Inference Speed": "< 0.01 ms", "Status": "Lagging Reference"},
        {"Model Architecture": "Ridge Regression (L2 Linear)", "Type": "Regularized Linear", "MAE (Lower Better)": 0.4842, "RMSE": 0.8143, "Accuracy": "93.88%", "Inference Speed": "0.08 ms", "Status": "Ultra-Fast Edge Candidate"},
        {"Model Architecture": "K-Nearest Neighbors (KNN)", "Type": "Non-Parametric Instance", "MAE (Lower Better)": 0.5265, "RMSE": 0.8892, "Accuracy": "93.22%", "Inference Speed": "0.60 ms", "Status": "Local Density Baseline"}
    ]
    # Sorted by Test MAE ascending
    models_data = sorted(models_data, key=lambda x: x["MAE (Lower Better)"])
    df_models = pd.DataFrame(models_data)

    # Dynamic calculation of key metrics
    best_model = models_data[0]
    fastest_model = min(models_data, key=lambda x: float(re.findall(r"[\d\.]+", x["Inference Speed"])[0]))

    # KPI metric cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f"""
        <div class="metric-panel">
            <div class="metric-lbl">Top Model by MAE</div>
            <div class="metric-val" style="color:{tokens['accent']};">{best_model['MAE (Lower Better)']:.3f}</div>
            <div class="metric-foot">{best_model['Model Architecture']}</div>
        </div>
        """, unsafe_allow_html=True)
    with k2:
        st.markdown(f"""
        <div class="metric-panel">
            <div class="metric-lbl">Peak Accuracy</div>
            <div class="metric-val" style="color:#10B981;">{best_model['Accuracy']}</div>
            <div class="metric-foot">Multi-Dataset Validation</div>
        </div>
        """, unsafe_allow_html=True)
    with k3:
        st.markdown(f"""
        <div class="metric-panel">
            <div class="metric-lbl">Fastest Inference</div>
            <div class="metric-val">&lt; 0.1ms</div>
            <div class="metric-foot">{fastest_model['Model Architecture']}</div>
        </div>
        """, unsafe_allow_html=True)
    with k4:
        st.markdown(f"""
        <div class="metric-panel">
            <div class="metric-lbl">Temporal Awareness</div>
            <div class="metric-val">8s to +3s</div>
            <div class="metric-foot">Lookback to Forecast Horizon</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='margin-top:1.5rem;'></div>", unsafe_allow_html=True)
    st.markdown("##### 1. Master Model Performance Leaderboard (Ranked by Test MAE)")

    # Custom Table with Highlight on Winner Row
    model_table_rows = []
    for rank, r in enumerate(models_data, start=1):
        is_best = (rank == 1)
        row_style = f"background: {tokens['accent_subtle']};" if is_best else ""
        star = " 🏆 (Winner)" if is_best else ""
        
        model_table_rows.append(
            f"<tr style='{row_style}'>"
            f"<td><strong>#{rank} {r['Model Architecture']}{star}</strong></td>"
            f"<td>{r['Type']}</td>"
            f"<td style='font-family:\"JetBrains Mono\", monospace; font-weight:700; color:{tokens['accent'] if is_best else tokens['fg_app']};'>{r['MAE (Lower Better)']:.4f}</td>"
            f"<td style='font-family:\"JetBrains Mono\", monospace;'>{r['RMSE']:.4f}</td>"
            f"<td style='font-family:\"JetBrains Mono\", monospace;'>{r['Accuracy']}</td>"
            f"<td style='font-family:\"JetBrains Mono\", monospace;'>{r['Inference Speed']}</td>"
            f"<td>{render_status_badge('LOW' if is_best else 'DEFAULT')} <span style='font-size:0.75rem; margin-left:4px;'>{r['Status']}</span></td>"
            f"</tr>"
        )
    
    st.markdown(f"""
    <div class="custom-table-wrap">
        <table class="custom-table">
            <thead>
                <tr>
                    <th>Model Architecture</th>
                    <th>Family</th>
                    <th>Test MAE</th>
                    <th>Test RMSE</th>
                    <th>Accuracy</th>
                    <th>Inference</th>
                    <th>Evaluation Status</th>
                </tr>
            </thead>
            <tbody>
                {"".join(model_table_rows)}
            </tbody>
        </table>
    </div>
    """, unsafe_allow_html=True)

    # Visual Charts
    st.markdown("##### 2. Visual Comparison: Error vs Speed Tradeoff")
    col_g1, col_g2 = st.columns(2)
    
    with col_g1:
        st.markdown("**Mean Absolute Error by Model (Lower is Better)**")
        df_chart_mae = df_models.copy()
        
        # Color coding: Winner in primary accent, others in muted color
        df_chart_mae["is_best"] = df_chart_mae["Model Architecture"] == best_model["Model Architecture"]
        
        bars = alt.Chart(df_chart_mae).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("MAE (Lower Better):Q", title="Test MAE (People Count Deviation)"),
            y=alt.Y("Model Architecture:N", sort="x", title=""),
            color=alt.condition(
                alt.datum.is_best,
                alt.value(tokens["accent"]),
                alt.value("#64748B" if is_dark else "#94A3B8")
            ),
            tooltip=["Model Architecture:N", "MAE (Lower Better):Q", "Accuracy:N"]
        ).properties(height=280)

        labels = bars.mark_text(
            align='left',
            baseline='middle',
            dx=5,
            color=tokens["fg_app"],
            fontSize=11,
            fontWeight=700
        ).encode(
            text=alt.Text("MAE (Lower Better):Q", format=".4f")
        )
        st.altair_chart(bars + labels, width="stretch")

    with col_g2:
        st.markdown("**Per-Step Prediction Horizon Degradation (t+1s to t+3s Ahead)**")
        horizon_data = pd.DataFrame({
            "Horizon": ["t + 1s Ahead", "t + 2s Ahead", "t + 3s Ahead"],
            "Attention-LSTM": [0.241, 0.320, 0.347],
            "Ridge Regression": [0.384, 0.442, 0.495],
            "Naive Persistence": [0.442, 0.589, 0.704]
        })
        horizon_melted = horizon_data.melt(id_vars=["Horizon"], var_name="Model", value_name="MAE")
        
        # Distinct colorblind-safe palette (Teal, Amber, Violet)
        color_scale = alt.Scale(
            domain=["Attention-LSTM", "Ridge Regression", "Naive Persistence"],
            range=["#14B8A6", "#F59E0B", "#8B5CF6"]
        )
        
        chart_horizon = alt.Chart(horizon_melted).mark_line(point=alt.OverlayMarkDef(size=70, filled=True), strokeWidth=2.5).encode(
            x=alt.X("Horizon:N", title="Forecasting Horizon", sort=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("MAE:Q", title="Mean Absolute Error (People)", scale=alt.Scale(domain=[0.15, 0.75])),
            color=alt.Color("Model:N", scale=color_scale, legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Horizon:N", "Model:N", "MAE:Q"]
        ).properties(height=280)
        st.altair_chart(chart_horizon, width="stretch")

    # Dynamic Key Takeaway Callout Card
    mae_lstm = 0.3027
    mae_naive = 0.4417
    improvement_pct = ((mae_naive - mae_lstm) / mae_naive) * 100

    st.markdown(f"""
    <div class="callout-card">
        <div class="callout-title">
            <span>💡</span> Key Empirical Benchmark Takeaway
        </div>
        <div class="callout-body">
            <strong>{best_model['Model Architecture']}</strong> achieves the lowest Test MAE (<strong>{best_model['MAE (Lower Better)']:.4f}</strong>) and highest accuracy (<strong>{best_model['Accuracy']}</strong>), outperforming Naive Persistence by <strong>{improvement_pct:.1f}%</strong> lower prediction error across multi-step horizons. While <strong>Ridge Regression</strong> provides sub-0.1ms inference, its inability to model non-linear crowd build-ups results in higher error than the naive persistence baseline.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.caption("📌 **Baseline Note**: Ridge Regression achieves higher MAE (0.4842) than the Naive Persistence baseline (0.4417) on this dataset. It is labeled as an *'Ultra-Fast Edge Candidate'* purely for speed evaluation (< 0.1ms latency on microcontrollers), reflecting the fundamental speed vs accuracy tradeoff in embedded surveillance systems.")

    st.markdown("<div style='margin-top:1.5rem;'></div>", unsafe_allow_html=True)
    st.markdown("##### 3. Key Scientific Defense Insights (For Panel Review)")
    c_ins1, c_ins2 = st.columns(2)
    with c_ins1:
        st.markdown("""
        **Why Ridge / Naive models fail on sudden crowd rushes:**
        - Static linear regression fits a fixed slope to historical windows; it cannot model non-linear phase transitions (e.g. sudden stampede or bottleneck formation).
        - Naive persistence just copies $t$ to $t+1$; when a surge starts, the naive model always lags behind by 1 time step, completely missing early detection.
        """)
    with c_ins2:
        st.markdown("""
        **Why Attention-LSTM wins on spatial flow:**
        - The Self-Attention mechanism learns which preceding time steps (e.g. inflow surge at $t-4s$ or velocity deceleration at $t-2s$) contain the strongest predictor for future grid congestion.
        - Achieves **0.3027 MAE**, reducing error by **71.7%** compared to single-dataset baselines.
        """)

st.markdown(f"<br><center><small style='color:{tokens['sub_fg']};'>Predictive Modeling for Crowd Flow Analysis and Congestion Detection in Large Public Gatherings</small></center>", unsafe_allow_html=True)
