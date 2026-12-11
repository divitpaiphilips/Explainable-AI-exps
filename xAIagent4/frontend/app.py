"""
Streamlit frontend for the CXR 4-XAI Agent.

Connects to the FastAPI backend to upload chest X-ray images,
run 4 XAI explainability methods, and display results interactively.

Features:
  - Image upload and XAI analysis
  - AI radiology report display
  - Findings detection with clinical context
  - Heatmap visualization with per-method and cross-method comparison
  - Chatbot for cross-questioning about results
  - Textual heatmap explanations with anatomical validation
  - Population statistics and normal comparison
  - True negative analysis
"""

import base64
import io
import json
import os
import zipfile

from dotenv import load_dotenv
import requests
import streamlit as st
from PIL import Image

# Load environment variables from .env file
load_dotenv()

API_BASE = os.getenv("API_BASE_URL", "http://localhost:8081")
API_HTTP = requests.Session()
API_HTTP.trust_env = False

# ── Page config ───────────────────────────────────────────────

st.set_page_config(
    page_title="CXR 4-XAI Agent",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────

st.markdown(
    """
    <style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
    }
    .method-header {
        background: linear-gradient(90deg, #1f77b4 0%, #2ca02c 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
    }
    .finding-badge {
        display: inline-block;
        background-color: #e8f5e9;
        border: 1px solid #4caf50;
        border-radius: 16px;
        padding: 4px 12px;
        margin: 2px 4px;
        font-size: 0.85em;
        color: #2e7d32;
    }
    .finding-badge-neg {
        display: inline-block;
        background-color: #fce4ec;
        border: 1px solid #e57373;
        border-radius: 16px;
        padding: 4px 12px;
        margin: 2px 4px;
        font-size: 0.85em;
        color: #c62828;
    }
    .status-ok { color: #2ca02c; font-weight: bold; }
    .status-err { color: #d62728; font-weight: bold; }
    .stat-card {
        background: #f8f9fa;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
        border-left: 4px solid #1f77b4;
    }
    .stat-card-neg {
        background: #fafafa;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
        border-left: 4px solid #ff9800;
    }
    .validation-pass {
        background: #e8f5e9;
        padding: 8px 12px;
        border-radius: 4px;
        border-left: 4px solid #4caf50;
    }
    [data-testid="stMetricValue"] > div {
        font-size: 1rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

XAI_METHOD_NAMES = {
    "counterfactual": "Counterfactual Occlusion",
    "counterfactual_fused": "Counterfactual Fused",
    "vit_gradcam": "ViT Grad-CAM",
    "attroll": "Attention Rollout",
}

# ── Helper functions ──────────────────────────────────────────


def check_backend_health() -> bool:
    """Return True if the backend /health endpoint responds."""
    try:
        r = API_HTTP.get(f"{API_BASE}/health", timeout=5)
        return r.status_code == 200 and r.json().get("status") == "ok"
    except Exception:
        return False


def fetch_json(path: str):
    """GET a JSON endpoint from the backend."""
    try:
        r = API_HTTP.get(f"{API_BASE}{path}", timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"error": str(e)}


def post_json(path: str, data: dict):
    """POST JSON to the backend."""
    try:
        r = API_HTTP.post(f"{API_BASE}{path}", json=data, timeout=60)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"error": str(e)}


def run_pipeline(uploaded_file, include_negative_heatmaps: bool = False) -> dict:
    """
    POST the uploaded image to /run and return parsed results.

    Returns a dict with keys:
      - report: str
      - summary: dict
      - heatmaps: {method_name: {finding_name: PIL.Image}}
      - true_negative_heatmaps: {finding_name: {method_name: PIL.Image}}
      - guidance: list
      - error: str | None
    """
    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
    params = {"return_type": "zip"}
    if include_negative_heatmaps:
        params["include_negative_heatmaps"] = "true"
    try:
        resp = API_HTTP.post(
            f"{API_BASE}/run",
            files=files,
            params=params,
            timeout=1800,
        )
    except requests.exceptions.ConnectionError:
        return {"error": "Cannot connect to backend. Is the agent running?"}
    except requests.exceptions.Timeout:
        return {"error": "Request timed out. The pipeline may still be processing."}

    if resp.status_code != 200:
        detail = resp.text
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:
            pass
        return {"error": f"Backend returned {resp.status_code}: {detail}"}

    # Parse the ZIP
    try:
        zf = zipfile.ZipFile(io.BytesIO(resp.content))
    except zipfile.BadZipFile:
        return {"error": "Received invalid ZIP from backend."}

    result = {"report": "", "summary": {}, "heatmaps": {},
              "true_negative_heatmaps": {}, "guidance": [], "error": None}

    for name in zf.namelist():
        if name.endswith("report.txt"):
            result["report"] = zf.read(name).decode("utf-8", errors="replace")
        elif name.endswith("summary.json"):
            result["summary"] = json.loads(zf.read(name))
        elif name.lower().endswith((".png", ".jpg", ".jpeg")):
            parts = name.replace("\\", "/").split("/")
            # Check if it's a true negative heatmap
            if "true_negatives" in parts:
                tn_idx = parts.index("true_negatives")
                if len(parts) > tn_idx + 2:
                    finding_key = parts[tn_idx + 1]
                    filename = parts[-1]
                    if finding_key not in result["true_negative_heatmaps"]:
                        result["true_negative_heatmaps"][finding_key] = {}
                    for method_key in XAI_METHOD_NAMES:
                        if method_key in filename:
                            result["true_negative_heatmaps"][finding_key][method_key] = \
                                Image.open(io.BytesIO(zf.read(name)))
                            break
            elif len(parts) >= 2:
                method = parts[-2]
                finding = os.path.splitext(parts[-1])[0]
                if method not in result["heatmaps"]:
                    result["heatmaps"][method] = {}
                result["heatmaps"][method][finding] = Image.open(io.BytesIO(zf.read(name)))

    return result


def start_chat_session(result: dict) -> str:
    """Start a chat session with the analysis context."""
    heatmap_metadata = {}
    for method, findings_map in result.get("heatmaps", {}).items():
        heatmap_metadata[method] = list(findings_map.keys())

    data = {
        "report": result.get("report", ""),
        "findings": result.get("summary", {}).get("findings", []),
        "summary": result.get("summary", {}),
        "heatmap_metadata": heatmap_metadata,
    }
    resp = post_json("/chat/start", data)
    return resp.get("session_id", "")


def send_chat_message(session_id: str, message: str) -> str:
    """Send a chat message and get a response."""
    resp = post_json("/chat/message", {
        "session_id": session_id,
        "message": message,
    })
    if "error" in resp:
        return f"Error: {resp['error']}"
    return resp.get("response", "No response received.")


def _pil_to_b64(img) -> str:
    """Convert a PIL Image to a base64-encoded PNG string."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ── Sidebar ───────────────────────────────────────────────────

with st.sidebar:
    st.image(
        "https://img.icons8.com/fluency/96/artificial-intelligence.png",
        width=64,
    )
    st.title("CXR 4-XAI Agent")
    st.caption("Explainable AI for Chest X-Rays")

    st.divider()

    # Backend status
    healthy = check_backend_health()
    if healthy:
        st.markdown('<span class="status-ok">● Backend Online</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-err">● Backend Offline</span>', unsafe_allow_html=True)
        st.info(f"Expected at: `{API_BASE}`")

    st.divider()

    # Knowledge base sections
    kb_section = st.selectbox(
        "📚 Knowledge Base",
        ["—", "XAI Methods", "Clinical Findings", "Population Statistics",
         "Input Requirements", "Output Format", "Troubleshooting"],
    )

    if kb_section == "XAI Methods":
        data = fetch_json("/methods")
        if "error" not in data:
            for key, info in data.items():
                with st.expander(info.get("full_name", key)):
                    st.markdown(f"**What it does:** {info.get('plain_english', '')}")
                    st.markdown(f"**How to read:** {info.get('how_to_read', '')}")
        else:
            st.error(data["error"])

    elif kb_section == "Clinical Findings":
        data = fetch_json("/findings")
        if "error" not in data:
            for finding, desc in data.items():
                with st.expander(finding):
                    st.write(desc)
        else:
            st.error(data["error"])

    elif kb_section == "Population Statistics":
        data = fetch_json("/stats")
        if "error" not in data:
            for finding, stats in data.items():
                with st.expander(f"{finding} ({stats.get('prevalence_percent', '?')}%)"):
                    st.markdown(f"**Key Metric:** {stats.get('key_metric', 'N/A')}")
                    st.markdown(f"**Positive Range:** {stats.get('positive_range', 'N/A')}")
                    st.markdown(f"**Normal Range:** {stats.get('negative_range', 'N/A')}")
                    st.markdown(f"**Anatomical Region:** {stats.get('anatomical_region', 'N/A')}")
                    st.caption(stats.get('demographic_note', ''))
        else:
            st.error(data.get("error", "Could not load stats."))

    elif kb_section == "Input Requirements":
        data = fetch_json("/input-requirements")
        if "error" not in data:
            for key, val in data.items():
                label = key.replace("_", " ").title()
                if isinstance(val, list):
                    st.markdown(f"**{label}:**")
                    for item in val:
                        st.markdown(f"- {item}")
                else:
                    st.markdown(f"**{label}:** {val}")
        else:
            st.error(data["error"])

    elif kb_section == "Output Format":
        data = fetch_json("/output-format")
        if "error" not in data:
            st.markdown(f"**Delivery:** {data.get('delivery', '')}")
            st.markdown("**ZIP Contents:**")
            for item, desc in data.get("zip_contents", {}).items():
                st.markdown(f"- `{item}` — {desc}")
            st.markdown(f"**Interpreting Heatmaps:** {data.get('interpreting_heatmaps', '')}")
        else:
            st.error(data["error"])

    elif kb_section == "Troubleshooting":
        data = fetch_json("/troubleshooting")
        if "error" not in data and isinstance(data, list):
            for entry in data:
                with st.expander(entry.get("problem", "Issue")):
                    st.markdown("**Causes:**")
                    for c in entry.get("causes", []):
                        st.markdown(f"- {c}")
                    st.markdown("**Suggestions:**")
                    for s in entry.get("suggestions", []):
                        st.markdown(f"- {s}")
        else:
            st.error(data.get("error", "Could not load troubleshooting data."))

# ── Main area ─────────────────────────────────────────────────

st.markdown("<h1 class='main-header'>🩻 CXR 4-XAI Analysis</h1>", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align:center; color:gray;'>"
    "Upload one or more chest X-ray images to generate AI radiology reports "
    "and 4 explainability heatmaps for each detected clinical finding."
    "</p>",
    unsafe_allow_html=True,
)

# File upload
col_upload, col_preview = st.columns([1, 1])

with col_upload:
    uploaded_files = st.file_uploader(
        "Upload Chest X-Ray Image(s)",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
        help="Frontal PA or AP chest X-ray(s) in PNG or JPEG format.",
    )

with col_preview:
    if uploaded_files:
        if len(uploaded_files) == 1:
            st.image(uploaded_files[0], caption=uploaded_files[0].name, use_container_width=True)
        else:
            cols = st.columns(min(len(uploaded_files), 3))
            for i, uf in enumerate(uploaded_files):
                with cols[i % min(len(uploaded_files), 3)]:
                    st.image(uf, caption=uf.name, use_container_width=True)

# Run button
if uploaded_files:
    if st.button("🚀 Run XAI Analysis", type="primary", use_container_width=True):
        if not healthy:
            st.error("Backend is offline. Please start the agent first.")
        else:
            all_results = {}
            uploaded_images = {}
            progress_bar = st.progress(0, text="Starting analysis...")
            errors = []
            for idx, uf in enumerate(uploaded_files):
                progress_bar.progress(
                    (idx) / len(uploaded_files),
                    text=f"Processing {uf.name} ({idx + 1}/{len(uploaded_files)})...",
                )
                result = run_pipeline(uf, include_negative_heatmaps=True)
                if result.get("error"):
                    errors.append(f"{uf.name}: {result['error']}")
                else:
                    all_results[uf.name] = result
                    uploaded_images[uf.name] = uf.getvalue()
            progress_bar.progress(1.0, text="Done!")

            for err in errors:
                st.error(err)

            if all_results:
                st.success(f"Analysis complete for {len(all_results)} image(s)!")
                st.session_state["results"] = all_results
                st.session_state["uploaded_images"] = uploaded_images
                # Auto-start chat session with the first result
                first_result = next(iter(all_results.values()))
                if first_result.get("report"):
                    session_id = start_chat_session(first_result)
                    if session_id:
                        st.session_state["chat_session_id"] = session_id
                        st.session_state["chat_messages"] = []

# ── Display results ───────────────────────────────────────────

if "results" in st.session_state and st.session_state["results"]:
    all_results = st.session_state["results"]
    image_names = list(all_results.keys())

    # Image selector (only shown when multiple images were analysed)
    if len(image_names) > 1:
        selected_image = st.selectbox(
            "🖼️ Select image to view results:",
            image_names,
            key="image_selector",
        )
    else:
        selected_image = image_names[0]

    result = all_results[selected_image]

    # Show selected original image
    uploaded_images = st.session_state.get("uploaded_images", {})
    selected_image_bytes = uploaded_images.get(selected_image)

    # Tabs for results
    tab_report, tab_findings, tab_heatmaps, tab_explain, tab_stats, tab_chat, tab_summary = st.tabs(
        ["📄 Report", "🔍 Findings", "🗺️ Heatmaps", "📝 Explanations",
         "📊 Statistics & Comparison", "💬 Chat", "📋 Summary"]
    )

    # ── Report tab ──
    with tab_report:
        st.subheader("AI Radiology Report")
        report_text = result.get("report", "")
        if report_text:
            st.text_area("Report", report_text, height=300, disabled=True)
        else:
            st.info("No report text found in the results.")

    # ── Findings tab ──
    with tab_findings:
        st.subheader("Detected Clinical Findings")
        summary = result.get("summary", {})
        findings = summary.get("findings", [])

        if findings:
            cols = st.columns(3)
            for i, finding in enumerate(findings):
                with cols[i % 3]:
                    st.markdown(
                        f'<span class="finding-badge">✅ {finding}</span>',
                        unsafe_allow_html=True,
                    )
        else:
            st.info("No findings extracted from the summary.")

        # Show negative findings
        neg_findings = summary.get("negative_findings", [])
        if neg_findings:
            st.divider()
            st.subheader("Screened & Not Detected (True Negatives)")
            cols = st.columns(4)
            for i, nf in enumerate(neg_findings):
                with cols[i % 4]:
                    st.markdown(
                        f'<span class="finding-badge-neg">— {nf}</span>',
                        unsafe_allow_html=True,
                    )

        # Show summary JSON
        if summary:
            with st.expander("Raw Summary JSON"):
                st.json(summary)

    # ── Heatmaps tab ──
    with tab_heatmaps:
        st.subheader("🗺️ Heatmap Comparison")
        st.caption("Select a finding to view all 4 XAI method heatmaps side by side.")

        heatmaps = result.get("heatmaps", {})
        if not heatmaps:
            st.info("No heatmap images found in the results.")
        else:
            detected_findings = result.get("summary", {}).get("findings", [])

            # Build mapping: for each detected finding, find matching heatmap
            # keys across all methods. Heatmap filenames contain the finding
            # label slug (e.g. "finding_01_cardiomegaly", "f01_cardiomegaly_counterfactual")
            def _finding_slug(finding_name):
                return finding_name.lower().replace(" ", "_").replace("/", "_")[:25]

            def _find_heatmap_key(method_heatmaps, finding_slug):
                """Find the heatmap key that contains this finding slug."""
                for key in method_heatmaps:
                    if finding_slug in key.lower():
                        return key
                return None

            # Check which findings have at least one matching heatmap
            selectable_findings = []
            for f in detected_findings:
                slug = _finding_slug(f)
                for method_maps in heatmaps.values():
                    if _find_heatmap_key(method_maps, slug):
                        selectable_findings.append(f)
                        break

            if selectable_findings:
                selected_finding_name = st.selectbox(
                    "Select a finding:",
                    selectable_findings,
                    key="heatmap_finding_select",
                )

                if selected_finding_name:
                    slug = _finding_slug(selected_finding_name)
                    st.markdown(f"**{selected_finding_name}** — all 4 XAI methods:")

                    method_keys = list(XAI_METHOD_NAMES.keys())
                    cols = st.columns(4)
                    for i, method in enumerate(method_keys):
                        with cols[i]:
                            st.markdown(f"**{XAI_METHOD_NAMES[method]}**")
                            if method in heatmaps:
                                key = _find_heatmap_key(heatmaps[method], slug)
                                if key:
                                    st.image(heatmaps[method][key], use_container_width=True)
                                else:
                                    st.caption("Not available")
                            else:
                                st.caption("Not available")
            elif detected_findings:
                st.info("No heatmaps generated for detected findings.")
            else:
                st.info("No clinical findings were detected.")

    # ── Explanations tab ──
    with tab_explain:
        st.subheader("📝 AI-Powered Heatmap Explanations")
        st.caption("Select a finding and XAI method. The AI will examine both the "
                   "original X-ray and the heatmap to explain what the model looked at, "
                   "why, and how it connects to the report.")

        detected_findings = result.get("summary", {}).get("findings", [])
        actionable = [f for f in detected_findings if f.lower() != "no finding"]
        heatmaps = result.get("heatmaps", {})

        if actionable:
            col_f, col_m = st.columns(2)
            with col_f:
                explain_finding = st.selectbox(
                    "Finding:",
                    actionable,
                    key="explain_finding_select",
                )
            with col_m:
                explain_method = st.selectbox(
                    "XAI Method:",
                    list(XAI_METHOD_NAMES.keys()),
                    format_func=lambda m: XAI_METHOD_NAMES.get(m, m),
                    key="explain_method_select",
                )

            if explain_finding and explain_method:
                # Show the heatmap alongside the original for context
                slug = _finding_slug(explain_finding)
                heatmap_img = None
                if explain_method in heatmaps:
                    key = _find_heatmap_key(heatmaps[explain_method], slug)
                    if key:
                        heatmap_img = heatmaps[explain_method][key]

                col_xray, col_hm = st.columns(2)
                with col_xray:
                    if selected_image_bytes is not None:
                        st.image(selected_image_bytes, caption="Original X-ray", use_container_width=True)
                with col_hm:
                    if heatmap_img:
                        st.image(heatmap_img,
                                 caption=f"{XAI_METHOD_NAMES.get(explain_method, explain_method)} — {explain_finding}",
                                 use_container_width=True)
                    else:
                        st.info("No heatmap available for this finding/method combination.")

                if st.button("🔍 Generate Visual Explanation", key="gen_visual_explain",
                             use_container_width=True, type="primary"):
                    if heatmap_img is None:
                        st.warning("No heatmap found for this finding/method. "
                                   "Try a different method.")
                    elif selected_image_bytes is None:
                        st.warning("Original X-ray image not available.")
                    else:
                        with st.spinner("Analyzing images with AI... this may take a moment."):
                            xray_b64 = base64.b64encode(selected_image_bytes).decode("utf-8")
                            hm_b64 = _pil_to_b64(heatmap_img)
                            resp = post_json("/explain/visual", {
                                "finding": explain_finding,
                                "method": explain_method,
                                "xray_b64": xray_b64,
                                "heatmap_b64": hm_b64,
                                "report": result.get("report", ""),
                                "is_positive": True,
                            })
                        if "error" in resp:
                            st.error(resp["error"])
                        else:
                            cache_key = f"visual_explain_{explain_finding}_{explain_method}"
                            st.session_state[cache_key] = resp.get("explanation", "")

                # Show cached explanation if available
                cache_key = f"visual_explain_{explain_finding}_{explain_method}"
                if cache_key in st.session_state and st.session_state[cache_key]:
                    st.divider()
                    st.markdown(st.session_state[cache_key])

        else:
            st.info("No actionable findings detected — the study appears normal.")

    # ── Statistics & Comparison tab ──
    with tab_stats:
        st.subheader("📊 Population Statistics & Normal Comparison")
        st.caption("How this image compares to population data from CheXpert, MIMIC-CXR, and NIH ChestX-ray14.")

        detected_findings = result.get("summary", {}).get("findings", [])
        all_labels = [
            "Enlarged Cardiomediastinum", "Cardiomegaly",
            "Lung Opacity", "Lung Lesion", "Edema", "Consolidation",
            "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion",
            "Pleural Other", "Fracture", "Support Devices",
        ]
        detected_lower = {f.lower() for f in detected_findings}

        # ── Detected findings ──
        if detected_findings and detected_findings != ["no finding"]:
            st.markdown("### ✅ Detected Findings")
            actionable_detected = [f for f in detected_findings if f.lower() != "no finding"]
            det_finding_select = st.selectbox(
                "Select finding:",
                actionable_detected,
                key="det_finding_stats",
            )

            if det_finding_select:
                stats_data = fetch_json(f"/stats/{det_finding_select}")
                if "error" not in stats_data:
                    s = list(stats_data.values())[0] if stats_data else {}

                    # Top metrics row
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Prevalence", f"{s.get('prevalence_percent', '?')}%")
                    c2.metric("Key Metric", s.get("key_metric", "—"))
                    c3.metric("Positive Range", s.get("positive_range", "—"))
                    c4.metric("Normal Range", s.get("negative_range", "—"))

                    # Two-column comparison
                    left, right = st.columns(2)
                    with left:
                        st.markdown(
                            f'<div class="stat-card">'
                            f'<strong>🔴 Average Patient WITH {det_finding_select}</strong><br><br>'
                            f'{s.get("description_positive", "N/A")}'
                            f'</div>', unsafe_allow_html=True)
                    with right:
                        st.markdown(
                            f'<div class="stat-card-neg">'
                            f'<strong>🟢 Average Patient WITHOUT {det_finding_select}</strong><br><br>'
                            f'{s.get("description_negative", "N/A")}'
                            f'</div>', unsafe_allow_html=True)

                    # Where does this image stand?
                    st.markdown(
                        f'<div style="background:#e3f2fd; padding:12px; border-radius:6px; '
                        f'border-left:4px solid #1565c0; margin:8px 0;">'
                        f'<strong>📍 This Image:</strong> The model detected '
                        f'<strong>{det_finding_select.lower()}</strong>, placing it in the '
                        f'<strong>positive population</strong> '
                        f'({s.get("positive_range", "N/A")}). '
                        f'A normal patient would show: {s.get("negative_range", "N/A")}.'
                        f'</div>', unsafe_allow_html=True)

                    # Heatmap relation
                    st.markdown(f"**🗺️ Heatmap expectation:** {s.get('heatmap_expectation_positive', '')}")

                    # Co-findings
                    co = s.get("common_co_findings", [])
                    if co:
                        detected_co = [c for c in co if c.lower() in detected_lower]
                        if detected_co:
                            st.success(f"Co-occurring findings also detected: {', '.join(detected_co)}")
                        st.caption(f"Common co-findings: {', '.join(co)} · {s.get('demographic_note', '')}")

        # ── True negative analysis ──
        st.divider()
        st.markdown("### 🔬 True Negative Analysis")
        st.caption("Findings the model screened for and concluded are absent.")

        not_detected = [l for l in all_labels if l.lower() not in detected_lower]

        if not_detected:
            neg_finding_select = st.selectbox(
                "Select finding:",
                not_detected,
                key="neg_finding_stats",
            )

            if neg_finding_select:
                stats_data = fetch_json(f"/stats/{neg_finding_select}")
                if "error" not in stats_data:
                    s = list(stats_data.values())[0] if stats_data else {}

                    # Verdict
                    st.markdown(
                        f'<div class="validation-pass">'
                        f'✅ <strong>{neg_finding_select} — NOT DETECTED</strong> · '
                        f'The model examined the {s.get("anatomical_region", "relevant region").lower()} '
                        f'and did not find patterns consistent with {neg_finding_select.lower()}.'
                        f'</div>', unsafe_allow_html=True)

                    # Comparison columns
                    left, right = st.columns(2)
                    with left:
                        st.markdown(
                            f'<div class="stat-card">'
                            f'<strong>🔴 If {neg_finding_select} WERE present</strong><br>'
                            f'<em>Prevalence: {s.get("prevalence_percent", "?")}%</em><br>'
                            f'<em>{s.get("key_metric", "Metric")}: {s.get("positive_range", "N/A")}</em><br><br>'
                            f'{s.get("description_positive", "N/A")}'
                            f'</div>', unsafe_allow_html=True)
                    with right:
                        st.markdown(
                            f'<div class="stat-card-neg">'
                            f'<strong>🟢 Normal (this image)</strong><br>'
                            f'<em>{s.get("key_metric", "Metric")}: {s.get("negative_range", "N/A")}</em><br><br>'
                            f'{s.get("description_negative", "N/A")}'
                            f'</div>', unsafe_allow_html=True)

                    st.markdown(f"**🗺️ Expected heatmap (true negative):** {s.get('heatmap_expectation_negative', '')}")

                    # Show true negative heatmaps if available
                    tn_key = neg_finding_select.lower().replace(" ", "_")
                    tn_heatmaps = result.get("true_negative_heatmaps", {})
                    if tn_key in tn_heatmaps:
                        st.markdown("**True Negative Heatmaps:**")
                        tn_methods = tn_heatmaps[tn_key]
                        cols = st.columns(len(tn_methods))
                        for i, (m_key, img) in enumerate(tn_methods.items()):
                            with cols[i]:
                                st.caption(XAI_METHOD_NAMES.get(m_key, m_key))
                                st.image(img, use_container_width=True)

                    st.caption(s.get("demographic_note", ""))
        else:
            st.info("All CheXpert findings were detected — no true negatives to analyze.")

    # ── Chat tab ──
    with tab_chat:
        st.subheader("💬 Clinical Assistant Chat")
        st.caption("Ask questions about the analysis results, findings, heatmaps, "
                   "XAI methods, clinical context, or request comparisons. "
                   "The assistant has full context of your analysis.")

        # Initialize chat if not already done
        if "chat_session_id" not in st.session_state:
            if result.get("report"):
                session_id = start_chat_session(result)
                if session_id:
                    st.session_state["chat_session_id"] = session_id
                    st.session_state["chat_messages"] = []
                else:
                    st.warning("Could not start chat session. Is the backend running?")
            else:
                st.info("Run an analysis first to enable the chat assistant.")

        if "chat_session_id" in st.session_state and st.session_state["chat_session_id"]:
            # Display chat history
            for msg in st.session_state.get("chat_messages", []):
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

            # Suggested questions
            if not st.session_state.get("chat_messages"):
                st.markdown("**Suggested questions:**")
                suggestions = []
                detected = result.get("summary", {}).get("findings", [])
                if detected:
                    suggestions.append(f"What does the heatmap show for {detected[0]}?")
                    suggestions.append(f"Is the {detected[0]} finding anatomically validated?")
                    if len(detected) > 1:
                        suggestions.append(f"Are {detected[0]} and {detected[1]} related?")
                suggestions.extend([
                    "What would a normal X-ray look like compared to this one?",
                    "Explain the difference between attention rollout and Grad-CAM.",
                    "Which findings were not detected and why?",
                    "How confident should I be in these results?",
                ])
                for i, suggestion in enumerate(suggestions[:6]):
                    if st.button(suggestion, key=f"suggestion_{i}"):
                        st.session_state["chat_input_prefill"] = suggestion
                        st.rerun()

            # Chat input
            prefill = st.session_state.pop("chat_input_prefill", None)
            user_input = st.chat_input("Ask about the analysis...", key="chat_input")

            if prefill:
                user_input = prefill

            if user_input:
                st.session_state["chat_messages"].append({
                    "role": "user",
                    "content": user_input,
                })
                with st.chat_message("user"):
                    st.markdown(user_input)

                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        response = send_chat_message(
                            st.session_state["chat_session_id"],
                            user_input,
                        )
                    st.markdown(response)

                st.session_state["chat_messages"].append({
                    "role": "assistant",
                    "content": response,
                })

    # ── Summary tab ──
    with tab_summary:
        st.subheader("📋 Analysis Summary")
        summary = result.get("summary", {})
        findings = summary.get("findings", [])
        neg_findings = summary.get("negative_findings", [])
        methods_used = summary.get("xai_methods", list(XAI_METHOD_NAMES.keys()))
        heatmap_count = summary.get("heatmap_count", summary.get("num_heatmaps", "—"))

        # Top metrics
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Detected", len(findings))
        col2.metric("Not Detected", len(neg_findings) if neg_findings else "—")
        col3.metric("Methods", len(methods_used))
        col4.metric("Heatmaps", heatmap_count)

        # Detected findings
        if findings:
            st.markdown("**✅ Detected Findings:**")
            badges = " ".join(
                f'<span class="finding-badge">✅ {f}</span>' for f in findings
            )
            st.markdown(badges, unsafe_allow_html=True)

        # Not detected findings
        if neg_findings:
            st.markdown("**❌ Not Detected (True Negatives):**")
            badges = " ".join(
                f'<span class="finding-badge-neg">— {f}</span>' for f in neg_findings
            )
            st.markdown(badges, unsafe_allow_html=True)

        # Methods used
        if methods_used:
            st.markdown("**🔬 XAI Methods Used:**")
            methods_str = ", ".join(XAI_METHOD_NAMES.get(m, m) for m in methods_used)
            st.markdown(methods_str)

        # Heatmaps generated
        st.markdown(f"**🗺️ Heatmaps Generated:** {heatmap_count}")

        # Raw summary
        if summary:
            with st.expander("Raw Summary JSON"):
                st.json(summary)

        # Guidance tips
        guidance = result.get("guidance", [])
        if guidance:
            st.markdown("#### 💡 Tips & Guidance")
            for tip in guidance:
                if isinstance(tip, dict):
                    st.info(tip.get("message", str(tip)))
                else:
                    st.info(str(tip))

# ── Footer ────────────────────────────────────────────────────

st.divider()
st.markdown(
    "<p style='text-align:center; color:gray; font-size:0.8em;'>"
    "CXR 4-XAI Agent &mdash; Explainable AI for Chest X-Ray Analysis &mdash; "
    "Powered by CXR-LLaVA-v2 &mdash; "
    "Chat, Explanations, Statistics &amp; True Negative Analysis"
    "</p>",
    unsafe_allow_html=True,
)
