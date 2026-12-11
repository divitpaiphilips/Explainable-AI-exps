"""
CXR-LLaVA XAI Viewer — Streamlit App
=====================================
Page 1: Compare 5 XAI techniques side-by-side for each finding
Page 2: Epoch-wise Grad-CAM progression with slider
"""

import streamlit as st
import json
import os
import re as re_module
from pathlib import Path
from PIL import Image

# ───────────────────────── paths ─────────────────────────
BASE       = Path(__file__).resolve().parent
XAI_DIR    = BASE / "5xaiop"
EPOCH_DIR  = BASE / "cxrllavatrain" / "epochxai1op"
ORIG_IMG_DIR = Path("local/MIMICtest/images")

# The 5 XAI method sub-folder names (must match 5xai.py output)
METHOD_DIRS = ["attroll", "crossmodal_attr", "counterfactual",
               "token_region_attn", "vit_gradcam"]

METHOD_LABELS = {
    "attroll":           "Attention\nRollout",
    "crossmodal_attr":   "Cross-Modal\nAttribution",
    "counterfactual":    "Counterfactual\nOcclusion",
    "token_region_attn": "Token-Region\nAttention",
    "vit_gradcam":       "ViT\nGrad-CAM",
}

# CheXpert-14 labels used by epochxai.py
CHEXPERT_LABELS = [
    "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly",
    "Lung Opacity", "Lung Lesion", "Edema", "Consolidation", "Pneumonia",
    "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other",
    "Fracture", "Support Devices",
]

# ───────────────────────── helpers ─────────────────────────

def get_inference_images() -> list[str]:
    """Discover all image IDs that have output in 5xaiop/."""
    if not XAI_DIR.exists():
        return []
    return sorted(d.name for d in XAI_DIR.iterdir()
                  if d.is_dir() and not d.name.startswith("."))


def load_original_image(image_id: str) -> Image.Image | None:
    """Load the original CXR JPEG."""
    for ext in (".jpg", ".png"):
        p = ORIG_IMG_DIR / f"{image_id}{ext}"
        if p.exists():
            return Image.open(p)
    return None


def load_summary(image_id: str) -> dict | None:
    """Load summary.json from 5xaiop/<image_id>/."""
    p = XAI_DIR / image_id / "summary.json"
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return None


def load_report(image_id: str) -> str | None:
    """Load the generated report text."""
    p = XAI_DIR / image_id / "report.txt"
    if p.exists():
        return p.read_text().strip()
    return None


def get_gt_and_pred_findings(image_id: str) -> tuple[list[str], list[str]]:
    """Get GT findings and model-predicted findings from summary.json."""
    s = load_summary(image_id)
    if s:
        return s.get("gt_findings") or [], s.get("findings") or []
    return [], []


def _extract_finding_name(stem: str, method: str) -> str | None:
    """Extract the finding name from a heatmap filename given its method."""
    if method == "attroll":
        # finding_01_cardiomegaly.png -> cardiomegaly
        if stem.startswith("finding_"):
            return "_".join(stem.split("_")[2:])
    else:
        # fNN_<name>_<method_suffix>.png
        suffix = f"_{method}"
        if stem.endswith(suffix):
            parts = stem.split("_")
            if parts[0].startswith("f") and parts[0][1:].isdigit():
                suffix_parts = method.split("_")
                name_parts = parts[1 : len(parts) - len(suffix_parts)]
                return "_".join(name_parts)
    return None


def get_all_findings_for_image(image_id: str) -> list[str]:
    """
    Collect the union of all findings that have at least one heatmap
    across any of the 5 method sub-folders.
    """
    findings = set()
    img_dir = XAI_DIR / image_id
    if not img_dir.exists():
        return []

    for method in METHOD_DIRS:
        method_dir = img_dir / method
        if not method_dir.exists():
            continue
        for f in method_dir.iterdir():
            if f.suffix != ".png":
                continue
            name = _extract_finding_name(f.stem, method)
            if name:
                findings.add(name)

    return sorted(findings)


def find_heatmap(image_id: str, method: str, finding: str) -> Path | None:
    """Find a heatmap file matching the given finding in a method sub-folder."""
    d = XAI_DIR / image_id / method
    if not d.exists():
        return None

    finding_lower = finding.lower().replace(" ", "_")

    for f in sorted(d.iterdir()):
        if f.suffix != ".png":
            continue
        name = _extract_finding_name(f.stem, method)
        if name and name.lower() == finding_lower:
            return f
    return None


def format_finding_label(f: str) -> str:
    """Capitalize for display."""
    return f.replace("_", " ").title()


# ───────────────────────── Page Config ─────────────────────────
st.set_page_config(
    page_title="CXR-LLaVA XAI Viewer",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container { padding-top: 1rem; }
    .stImage > img { border-radius: 6px; }
    div[data-testid="stMetricValue"] { font-size: 1rem; }
</style>
""", unsafe_allow_html=True)

page = st.sidebar.radio("Page", ["XAI Technique Comparison", "Epoch-wise XAI Progression"], index=0)

# ═══════════════════════ PAGE 1 ═══════════════════════════════
if page == "XAI Technique Comparison":
    st.title("XAI Technique Comparison")
    st.caption("Compare 5 explainability techniques for CXR-LLaVA v2 on the same finding")

    # ── Image selector ──
    inference_images = get_inference_images()
    if not inference_images:
        st.error(f"No output found in {XAI_DIR}")
        st.stop()

    image_id = st.sidebar.selectbox("Select Image", inference_images)

    # ── Show original CXR ──
    orig = load_original_image(image_id)

    # ── GT vs Predicted findings ──
    gt_findings, pred_findings = get_gt_and_pred_findings(image_id)

    col_img, col_info = st.columns([1, 2])
    with col_img:
        if orig:
            st.image(orig, caption=f"Original CXR — {image_id}", use_container_width=True)
        else:
            st.warning("Original image not found")

    with col_info:
        st.markdown("#### Labels")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Ground Truth**")
            if gt_findings:
                for f in gt_findings:
                    st.markdown(f"- {format_finding_label(f)}")
            else:
                st.markdown("- *None*")
        with c2:
            st.markdown("**Model Predicted**")
            if pred_findings:
                for f in pred_findings:
                    st.markdown(f"- {format_finding_label(f)}")
            else:
                st.markdown("- *None*")

        # Show match breakdown
        gt_set = {f.lower().replace(" ", "_") for f in gt_findings}
        pred_set = {f.lower().replace(" ", "_") for f in pred_findings}
        matched = gt_set & pred_set
        model_only = pred_set - gt_set
        gt_only = gt_set - pred_set
        if matched:
            st.success(f"Matched: {', '.join(format_finding_label(f) for f in sorted(matched))}")
        if model_only:
            st.warning(f"Model only (false positives): {', '.join(format_finding_label(f) for f in sorted(model_only))}")
        if gt_only:
            st.error(f"GT only (missed): {', '.join(format_finding_label(f) for f in sorted(gt_only))}")

    st.divider()

    # ── Finding selector ──
    all_findings = get_all_findings_for_image(image_id)
    if not all_findings:
        st.info("No heatmap outputs found for this image.")
        st.stop()

    finding = st.selectbox(
        "Select Finding to compare",
        all_findings,
        format_func=format_finding_label,
    )

    # ── Report (expandable) ──
    with st.expander("Generated Report", expanded=False):
        report = load_report(image_id)
        if report:
            st.text(report)
        else:
            st.caption("No report")

    # ── 5-column heatmap comparison ──
    st.markdown(f"### Heatmaps for: **{format_finding_label(finding)}**")

    cols = st.columns(5)
    for i, method in enumerate(METHOD_DIRS):
        with cols[i]:
            st.markdown(f"**{METHOD_LABELS[method]}**")
            hm_path = find_heatmap(image_id, method, finding)
            if hm_path and hm_path.exists():
                st.image(Image.open(hm_path), use_container_width=True)
            else:
                st.caption("Not available for\nthis finding")

    # ── Description of techniques ──
    with st.expander("Technique Descriptions", expanded=False):
        st.markdown("""
| Technique | How it works |
|---|---|
| **Attention Rollout** | Rolls up ViT self-attention across layers, modulated by anatomical Gaussian priors per finding |
| **Cross-Modal Attribution** | Projects each ViT patch through the projector, computes cosine similarity with the finding's text embedding |
| **Counterfactual Occlusion** | Blacks out 8x8 grid cells one at a time, measures drop in alignment with the finding text |
| **Token-Region Attention** | Extracts LLM decoder attention from finding tokens back to image patch positions (teacher-forced) |
| **ViT Grad-CAM** | Backprops cosine similarity between projected patches and finding text through the last 4 ViT blocks |
        """)


# ═══════════════════════ PAGE 2 ═══════════════════════════════
elif page == "Epoch-wise XAI Progression":
    import io
    import hashlib

    st.title("Epoch-wise XAI Progression")
    st.caption("Watch how Attention Rollout & Counterfactual Occlusion heatmaps evolve over training epochs")

    # ── Hard-coded output root (from epochxai1.py) ──
    EPOCH_ROOT = Path("local/CXRLLaVAtest/cxrllavatrain/epochxai1op")

    if not EPOCH_ROOT.exists():
        st.error(f"Epoch output directory not found: {EPOCH_ROOT}")
        st.stop()

    # ── Discover epoch sub-folders: epoch_01 .. epoch_NN ──
    epoch_folders = sorted(
        [d for d in EPOCH_ROOT.iterdir() if d.is_dir() and d.name.startswith("epoch_")],
        key=lambda d: d.name,
    )
    if not epoch_folders:
        st.error("No epoch_XX directories found.")
        st.stop()

    num_epochs = len(epoch_folders)

    # ── Discover image stems from epoch_01 ──
    #    File pattern: {stem}_f{idx:02d}_{Finding_Name}_{method}.png
    #    e.g. example-case-1_f02_Cardiomegaly_attroll.png
    #    stem = example-case-1
    stems = set()
    for png in epoch_folders[0].glob("*.png"):
        m = re_module.search(r"_f(\d{2})_", png.name)
        if m:
            stems.add(png.name[: m.start()])
    stems = sorted(stems)

    if not stems:
        st.error("No heatmap PNGs found in first epoch directory.")
        st.stop()

    # ── Image selector ──
    selected_stem = st.sidebar.selectbox("Select Image", stems)

    # ── Original CXR ──
    orig = load_original_image(selected_stem)

    # ── GT Labels ──
    NEGATION_PATTERNS = [
        r'\bno\s+', r'\bnot\s+', r'\bwithout\s+', r'\babsent\b',
        r'\bdenied\b', r'\brules?\s+out\b', r'\bnegative\b',
        r'\bno\s+evidence\b', r'\bnone\b', r'\bfree\s+of\b',
    ]
    LABEL_VARIATIONS_MAP = {
        "no finding": ["no finding", "no acute", "unremarkable", "normal", "clear lungs", "no abnormality"],
        "enlarged cardiomediastinum": ["enlarged cardiomediastinum", "mediastinal widening", "widened mediastinum"],
        "cardiomegaly": ["cardiomegaly", "enlarged heart", "cardiac enlargement", "heart enlargement",
                         "enlarged cardiac", "heart is enlarged", "mildly enlarged", "moderately enlarged"],
        "lung opacity": ["lung opacity", "opacity", "opacities", "opacification", "airspace opacity", "ground glass"],
        "lung lesion": ["lung lesion", "lesion", "mass", "nodule", "nodules"],
        "edema": ["edema", "pulmonary edema", "vascular congestion", "fluid overload"],
        "consolidation": ["consolidation", "consolidative", "airspace disease"],
        "pneumonia": ["pneumonia", "infectious process", "infection"],
        "atelectasis": ["atelectasis", "atelectatic"],
        "pneumothorax": ["pneumothorax"],
        "pleural effusion": ["pleural effusion", "effusion", "effusions"],
        "pleural other": ["pleural other", "pleural thickening", "pleural abnormality", "pleurisy"],
        "fracture": ["fracture", "fractured", "rib fracture"],
        "support devices": ["support devices", "catheter", "tube", "line", "picc", "pacemaker",
                            "port", "device", "hardware", "wire", "drain", "tracheostomy"],
    }

    def _extract_gt(report: str) -> list[str]:
        rlow = report.lower()
        found = []
        for label, variations in LABEL_VARIATIONS_MAP.items():
            for var in variations:
                idx = rlow.find(var)
                if idx == -1:
                    continue
                ctx = rlow[max(0, idx - 40):idx]
                if any(re_module.search(p, ctx) for p in NEGATION_PATTERNS):
                    continue
                found.append(label)
                break
        return found if found else ["no finding"]

    jsonl_path = Path("local/MIMICtest/test.jsonl")
    gt_report = ""
    gt_findings_list = []
    if jsonl_path.exists():
        with open(jsonl_path) as fj:
            for line in fj:
                rec = json.loads(line)
                rec_id = rec.get("id", "")
                rec_img = rec.get("image", "").replace(".jpg", "").replace(".png", "")
                if rec_id == selected_stem or rec_img == selected_stem:
                    gt_report = (rec.get("conversation", [{}])[-1].get("value", "")
                                 if "conversation" in rec
                                 else rec.get("conversations", [{}])[-1].get("value", ""))
                    gt_findings_list = _extract_gt(gt_report)
                    break

    # ── Layout: original + GT ──
    col_img, col_info = st.columns([1, 2])
    with col_img:
        if orig:
            st.image(orig, caption=f"Original CXR — {selected_stem}", use_container_width=True)
        else:
            st.warning("Original image not found")
    with col_info:
        st.markdown("#### Ground Truth Labels")
        if gt_findings_list:
            for f in gt_findings_list:
                st.markdown(f"- {format_finding_label(f)}")
        else:
            st.markdown("- *No GT report available*")
        if gt_report:
            with st.expander("GT Report", expanded=False):
                st.text(gt_report)

    st.divider()

    # ── Finding selector ──
    finding_epoch = st.selectbox("Select CheXpert Finding", CHEXPERT_LABELS, index=0)
    finding_idx = CHEXPERT_LABELS.index(finding_epoch)
    # File part: f02_Cardiomegaly  (spaces become underscores)
    finding_file_part = f"f{finding_idx:02d}_{finding_epoch.replace(' ', '_')}"

    # ── Epoch slider ──
    epoch_num = st.slider("Epoch", min_value=1, max_value=num_epochs, value=1, step=1)

    # ── Helper: load image bytes from an absolute path ──
    def _load_png_bytes(abs_path: str) -> bytes | None:
        """Read raw PNG bytes. Returns None if file doesn't exist."""
        p = Path(abs_path)
        if not p.is_file():
            return None
        with open(p, "rb") as fh:
            return fh.read()

    # ── Build the two file names for a given epoch ──
    def _heatmap_path(epoch_n: int, method: str) -> str:
        """Return absolute path string for a specific epoch/method/finding/image."""
        fname = f"{selected_stem}_{finding_file_part}_{method}.png"
        return str(EPOCH_ROOT / f"epoch_{epoch_n:02d}" / fname)

    # ── Display: all 4 heatmaps in one row ──
    st.markdown(f"### XAI Heatmaps: **{finding_epoch}**")

    METHOD_NAMES = {"attroll": "Attention Rollout", "counterfactual": "Counterfactual Occlusion"}

    col_a, col_b, col_c, col_d = st.columns(4)

    # Col 1: Epoch 1 — Attention Rollout
    path_ep1_att = _heatmap_path(1, "attroll")
    bytes_ep1_att = _load_png_bytes(path_ep1_att)
    with col_a:
        st.markdown("**Ep 1 · Attn Rollout**")
        if bytes_ep1_att:
            st.image(bytes_ep1_att, caption=f"Epoch 1", use_container_width=True)
        else:
            st.caption(f"Missing")

    # Col 2: Epoch 1 — Counterfactual
    path_ep1_cf = _heatmap_path(1, "counterfactual")
    bytes_ep1_cf = _load_png_bytes(path_ep1_cf)
    with col_b:
        st.markdown("**Ep 1 · Counterfactual**")
        if bytes_ep1_cf:
            st.image(bytes_ep1_cf, caption=f"Epoch 1", use_container_width=True)
        else:
            st.caption(f"Missing")

    # Col 3: Selected Epoch — Attention Rollout
    path_sel_att = _heatmap_path(epoch_num, "attroll")
    bytes_sel_att = _load_png_bytes(path_sel_att)
    with col_c:
        st.markdown(f"**Ep {epoch_num} · Attn Rollout**")
        if bytes_sel_att:
            st.image(bytes_sel_att, caption=f"Epoch {epoch_num}", use_container_width=True)
        else:
            st.caption(f"Missing")

    # Col 4: Selected Epoch — Counterfactual
    path_sel_cf = _heatmap_path(epoch_num, "counterfactual")
    bytes_sel_cf = _load_png_bytes(path_sel_cf)
    with col_d:
        st.markdown(f"**Ep {epoch_num} · Counterfactual**")
        if bytes_sel_cf:
            st.image(bytes_sel_cf, caption=f"Epoch {epoch_num}", use_container_width=True)
        else:
            st.caption(f"Missing")

    # ── All-epochs filmstrip ──
    with st.expander("All Epochs Filmstrip", expanded=False):
        for method in ["attroll", "counterfactual"]:
            st.markdown(f"**{METHOD_NAMES[method]}**")
            film_cols = st.columns(min(num_epochs, 10))
            for ei, efolder in enumerate(epoch_folders):
                ep_n = int(efolder.name.split("_")[1])
                fpath = str(efolder / f"{selected_stem}_{finding_file_part}_{method}.png")
                fbytes = _load_png_bytes(fpath)
                with film_cols[ei % len(film_cols)]:
                    if fbytes:
                        st.image(fbytes, caption=f"Ep {ep_n}", use_container_width=True)
                    else:
                        st.caption(f"Ep {ep_n}\nN/A")
