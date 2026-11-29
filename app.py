"""
app.py
Robusta Coffee Leaf Pathology & Health Surveillance AI System
Enterprise Foliar Diagnostics & Agronomic IPM Prescription Platform
"""

import json
import os
import time
from datetime import datetime
from pathlib import Path
import numpy as np
from PIL import Image
import streamlit as st

# ==============================================================================
# Page Configuration & Styling
# ==============================================================================
st.set_page_config(
    page_title="Robusta Coffee Leaf AI — Foliar Pathology System",
    page_icon="🍃",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Enterprise Botanical High-Contrast Styling
st.markdown(
    """
    <style>
    /* Global Typography & Spacing */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', system-ui, -apple-system, sans-serif;
    }

    /* Enterprise Hero Banner */
    .leaf-hero-container {
        background: linear-gradient(135deg, #062b1a 0%, #0d4a2d 45%, #1b633d 100%);
        padding: 26px 32px;
        border-radius: 16px;
        color: #ffffff !important;
        margin-bottom: 24px;
        border: 1px solid rgba(255, 255, 255, 0.12);
        box-shadow: 0 10px 25px -5px rgba(6, 43, 26, 0.25);
    }
    .leaf-hero-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(16, 185, 129, 0.2);
        border: 1px solid rgba(52, 211, 153, 0.4);
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 700;
        letter-spacing: 0.5px;
        text-transform: uppercase;
        color: #6ee7b7 !important;
        margin-bottom: 10px;
    }
    .leaf-hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #ffffff !important;
        margin-bottom: 8px;
        letter-spacing: -0.5px;
        line-height: 1.2;
    }
    .leaf-hero-subtitle {
        font-size: 1.05rem;
        color: #d1fae5 !important;
        line-height: 1.55;
        max-width: 920px;
        margin: 0;
    }

    /* Badges */
    .badge-chip {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 6px 16px;
        border-radius: 30px;
        font-weight: 800;
        font-size: 1.05rem;
        letter-spacing: 0.2px;
    }
    .badge-healthy {
        background-color: #dcfce7;
        color: #14532d;
        border: 1.5px solid #22c55e;
    }
    .badge-rust {
        background-color: #ffe4e6;
        color: #881337;
        border: 1.5px solid #f43f5e;
    }
    .badge-mites {
        background-color: #fef3c7;
        color: #78350f;
        border: 1.5px solid #f59e0b;
    }

    /* Quality / Optical Check Card */
    .optical-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 12px 16px;
        margin-top: 10px;
        font-size: 0.88rem;
        color: #475569;
    }

    /* Probability Meter Rows */
    .prob-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 4px;
        font-size: 0.92rem;
        font-weight: 700;
        color: #1e293b;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# Constants & Agronomic Treatment Knowledge Base
# ==============================================================================
MODEL_FILENAME = "coffee_disease_model.keras"
CLASS_INDICES_FILENAME = "class_indices.json"
TARGET_IMG_SIZE = (224, 224)
CONFIDENCE_THRESHOLD_WARNING = 0.60

DEFAULT_CLASS_INDICES = {"healthy": 0, "mites": 1, "rust": 2}

CLASS_METADATA = {
    "healthy": {
        "display_name": "Healthy Robusta Foliage",
        "badge": "🟢 Healthy Leaf",
        "badge_class": "badge-healthy",
        "theme": "healthy",
        "icon": "🍃",
        "threat_level": "Minimal (Zero Pathogen Detected)",
        "threat_color": "#16a34a",
        "scientific_name": "Coffea canephora (Robusta)",
        "summary": "The coffee leaf exhibits optimal photosynthetic vigor, uniform chlorophyll distribution, intact epidermal cuticle, and zero visible foliar lesions.",
        "treatment": {
            "immediate": "No chemical intervention needed. Maintain routine field scouting and canopy hygiene.",
            "cultural": [
                "Maintain balanced soil N-P-K mineral nutrition aligned with seasonal soil and foliar tissue tests.",
                "Conduct structural desuckering and selective shade canopy thinning to maximize light penetration.",
                "Ensure weed-free mulch rings around tree basins to reduce moisture and nutrient competition."
            ],
            "monitoring": "Bi-weekly visual field scouting across representative lower and middle canopy transects."
        }
    },
    "rust": {
        "display_name": "Coffee Leaf Rust",
        "badge": "🔴 Coffee Leaf Rust",
        "badge_class": "badge-rust",
        "theme": "rust",
        "icon": "🍂",
        "threat_level": "Critical (High Defoliation Threat)",
        "threat_color": "#dc2626",
        "scientific_name": "Hemileia vastatrix",
        "summary": "Fungal urediniospores proliferating on the abaxial (underside) leaf surface, producing powdery orange-yellow lesions that trigger severe canopy defoliation and yield decline.",
        "treatment": {
            "immediate": "Apply protective copper-based fungicide (Copper Oxychloride 50% WP @ 2.5–3.0 g/L) or curative systemic triazole (Cyproconazole / Triadimefon) if incidence exceeds 5%.",
            "cultural": [
                "Sanitize infected branches and fallen leaf litter; bury or incinerate away from plantation rows.",
                "Prune shade trees to improve airflow and reduce micro-humidity duration below 80% on lower leaves.",
                "Apply potassium and calcium foliar feeds to strengthen leaf cuticle resistance against germ tube penetration."
            ],
            "monitoring": "Inspect abaxial leaf surfaces every 7 days during warm, rainy cycles; initiate protective spray at onset of monsoon rains."
        }
    },
    "mites": {
        "display_name": "Red Spider Mite Infestation",
        "badge": "🟠 Red Spider Mites",
        "badge_class": "badge-mites",
        "theme": "mites",
        "icon": "🕷️",
        "threat_level": "Elevated (Foliar Sap Depletion Threat)",
        "threat_color": "#d97706",
        "scientific_name": "Oligonychus coffeae",
        "summary": "Colonies of phytophagous mites piercing upper leaf epidermal cells and extracting sap, causing characteristic bronze stippling, chlorosis, and impaired photosynthesis.",
        "treatment": {
            "immediate": "Apply cold-pressed Horticultural Neem Oil (0.5%–1.0%) or selective miticide (Abamectin 1.8% EC / Spiromesifen), ensuring thorough coverage of the upper leaf surface.",
            "cultural": [
                "Dampen roadside border plantation rows to suppress dust deposits that accelerate mite proliferation.",
                "Discontinue broad-spectrum synthetic pyrethroids that exterminate beneficial predatory phytoseiid mites.",
                "Implement supplemental sprinkler misting or irrigation during protracted hot, dry spells."
            ],
            "monitoring": "Examine the adaxial (upper) leaf surfaces bi-weekly using a 10× hand lens, prioritizing sunny perimeter blocks."
        }
    }
}

THEME_PALETTES = {
    "healthy": {
        "card_bg": "#f0fdf4",
        "card_border": "#22c55e",
        "header_color": "#14532d",
        "divider_color": "#86efac",
        "action_bg": "#dcfce7",
        "action_border": "#16a34a",
        "action_label": "#15803d",
        "action_text": "#14532d",
        "culture_bg": "#ffffff",
        "culture_border": "#22c55e",
        "culture_label": "#15803d",
        "culture_text": "#1f2937",
        "monitor_bg": "#e0f2fe",
        "monitor_border": "#0284c7",
        "monitor_label": "#0369a1",
        "monitor_text": "#0c4a6e",
    },
    "rust": {
        "card_bg": "#fff1f2",
        "card_border": "#f43f5e",
        "header_color": "#881337",
        "divider_color": "#fecdd3",
        "action_bg": "#ffe4e6",
        "action_border": "#e11d48",
        "action_label": "#be123c",
        "action_text": "#881337",
        "culture_bg": "#ffffff",
        "culture_border": "#f43f5e",
        "culture_label": "#be123c",
        "culture_text": "#1f2937",
        "monitor_bg": "#fef2f2",
        "monitor_border": "#b91c1c",
        "monitor_label": "#991b1b",
        "monitor_text": "#7f1d1d",
    },
    "mites": {
        "card_bg": "#fffbeb",
        "card_border": "#f59e0b",
        "header_color": "#78350f",
        "divider_color": "#fde68a",
        "action_bg": "#fef3c7",
        "action_border": "#d97706",
        "action_label": "#b45309",
        "action_text": "#78350f",
        "culture_bg": "#ffffff",
        "culture_border": "#f59e0b",
        "culture_label": "#b45309",
        "culture_text": "#1f2937",
        "monitor_bg": "#fff7ed",
        "monitor_border": "#ea580c",
        "monitor_label": "#c2410c",
        "monitor_text": "#7c2d12",
    },
}

# ==============================================================================
# Model & Class Indices Loading
# ==============================================================================
@st.cache_resource(show_spinner=False)
def load_disease_model():
    current_dir = Path(__file__).resolve().parent
    model_path = current_dir / MODEL_FILENAME

    if not model_path.exists():
        return None, True, f"Model file '{MODEL_FILENAME}' was not found in {current_dir}."

    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(str(model_path))
        return model, False, None
    except Exception as e:
        return None, True, f"Error loading '{MODEL_FILENAME}': {str(e)}"


def load_class_indices():
    current_dir = Path(__file__).resolve().parent
    mapping_path = current_dir / CLASS_INDICES_FILENAME

    if mapping_path.exists():
        try:
            with open(mapping_path, "r", encoding="utf-8") as f:
                raw_mapping = json.load(f)
                class_to_idx = {k: int(v) for k, v in raw_mapping.items()}
        except Exception:
            class_to_idx = DEFAULT_CLASS_INDICES
    else:
        class_to_idx = DEFAULT_CLASS_INDICES

    idx_to_class = {v: k for k, v in class_to_idx.items()}
    return class_to_idx, idx_to_class


# ==============================================================================
# Image Preprocessing & Optical Analysis
# ==============================================================================
def assess_leaf_image_quality(image: Image.Image):
    """Computes optical quality metrics (resolution, sharpness, and botanical foliar validation)."""
    width, height = image.size
    aspect_ratio = width / height if height > 0 else 1.0
    
    # Sharpness proxy using variance of grayscale gradient
    gray = image.convert("L").resize((128, 128))
    arr_gray = np.array(gray, dtype=np.float32)
    gy, gx = np.gradient(arr_gray)
    sharpness_score = float(np.mean(gx**2 + gy**2))
    
    is_sharp = sharpness_score > 40.0
    is_adequate_res = width >= 224 and height >= 224

    # Botanical foliar tissue validation (HSV color spectrum analysis)
    from matplotlib.colors import rgb_to_hsv
    rgb_arr = np.array(image.convert("RGB").resize((128, 128)), dtype=np.float32) / 255.0
    hsv = rgb_to_hsv(rgb_arr)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    
    # Green chlorophyll mask (vegetation)
    green_mask = (h >= 0.18) & (h <= 0.48) & (s >= 0.15) & (v >= 0.10)
    # Rust / chlorotic / yellow-brown foliar tissue
    rust_yellow_mask = (h >= 0.08) & (h < 0.18) & (s >= 0.30) & (v >= 0.20)
    foliar_mask = green_mask | rust_yellow_mask
    
    green_pct = float(np.mean(green_mask)) * 100.0
    foliar_pct = float(np.mean(foliar_mask)) * 100.0
    
    # Valid leaf criteria: genuine plant tissue present
    is_valid_leaf = (green_pct >= 8.0) or (foliar_pct >= 18.0)

    return {
        "width": width,
        "height": height,
        "aspect_ratio": aspect_ratio,
        "sharpness_score": sharpness_score,
        "is_sharp": is_sharp,
        "is_adequate_res": is_adequate_res,
        "green_pct": green_pct,
        "foliar_pct": foliar_pct,
        "is_valid_leaf": is_valid_leaf
    }


def preprocess_leaf_image(image: Image.Image):
    if image.mode != "RGB":
        image = image.convert("RGB")
    
    image_resized = image.resize(TARGET_IMG_SIZE, Image.Resampling.BILINEAR)
    img_array = np.array(image_resized, dtype=np.float32)
    # The saved model already contains a built-in MobileNetV2 preprocess_input layer ([0, 255] -> [-1, 1]).
    # We pass float32 [0, 255] array directly to prevent double-preprocessing.
    img_batch = np.expand_dims(img_array, axis=0)
    return img_batch


def predict_disease(image: Image.Image, model, is_demo_mode: bool, idx_to_class: dict):
    num_classes = len(idx_to_class)
    start_time = time.perf_counter()

    if not is_demo_mode and model is not None:
        batch = preprocess_leaf_image(image)
        raw_probs = model.predict(batch, verbose=0)[0]
        probabilities = np.exp(raw_probs) / np.sum(np.exp(raw_probs)) if np.max(raw_probs) > 1.0 else raw_probs
    else:
        img_bytes = image.tobytes()
        seed_val = sum(img_bytes[:100]) if img_bytes else 42
        rng = np.random.default_rng(seed_val)
        simulated = rng.dirichlet(np.array([2.0, 2.0, 2.0]))
        top_idx = int(rng.integers(0, num_classes))
        simulated[top_idx] += 1.8
        probabilities = simulated / np.sum(simulated)

    latency_ms = (time.perf_counter() - start_time) * 1000.0
    best_idx = int(np.argmax(probabilities))
    predicted_class = idx_to_class.get(best_idx, "healthy")
    confidence = float(probabilities[best_idx])

    probs_dict = {
        idx_to_class.get(i, f"class_{i}"): float(probabilities[i])
        for i in range(num_classes)
    }
    return predicted_class, confidence, probs_dict, latency_ms


# ==============================================================================
# UI Component: Agronomic Prescription Card Renderer
# ==============================================================================
def render_prescription_card(meta: dict):
    import textwrap
    theme = meta.get("theme", "healthy")
    palette = THEME_PALETTES.get(theme, THEME_PALETTES["healthy"])
    treatment = meta["treatment"]
    icon = meta["icon"]
    title = meta["display_name"]

    cultural_items_html = "".join(
        f'<li style="margin-bottom: 7px; color: {palette["culture_text"]}; line-height: 1.45; font-size: 0.95rem;">{item}</li>'
        for item in treatment["cultural"]
    )

    card_html = textwrap.dedent(f"""
<div style="background-color: {palette['card_bg']}; border: 2.5px solid {palette['card_border']}; border-radius: 14px; padding: 22px; margin-top: 18px; box-shadow: 0 4px 14px rgba(0,0,0,0.06);">
    <div style="display: flex; align-items: center; gap: 10px; font-size: 1.25rem; font-weight: 800; color: {palette['header_color']}; border-bottom: 2px dashed {palette['divider_color']}; padding-bottom: 12px; margin-bottom: 16px;">
        <span style="font-size: 1.5rem;">{icon}</span>
        <span>🌾 Agronomic Prescription & Action Plan: {title}</span>
    </div>
    
    <!-- 1. Immediate Action -->
    <div style="background-color: {palette['action_bg']}; border-left: 5px solid {palette['action_border']}; border-radius: 8px; padding: 14px 16px; margin-bottom: 14px;">
        <div style="font-size: 0.82rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.6px; color: {palette['action_label']}; margin-bottom: 6px;">
            ⚡ Immediate Action Required:
        </div>
        <p style="font-size: 0.98rem; font-weight: 700; color: {palette['action_text']}; margin: 0; line-height: 1.5;">
            {treatment['immediate']}
        </p>
    </div>
    
    <!-- 2. Cultural & Canopy Management -->
    <div style="background-color: {palette['culture_bg']}; border-left: 5px solid {palette['culture_border']}; border: 1px solid {palette['card_border']}40; border-radius: 8px; padding: 14px 16px; margin-bottom: 14px;">
        <div style="font-size: 0.82rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.6px; color: {palette['culture_label']}; margin-bottom: 8px;">
            🌱 Cultural & Canopy Management:
        </div>
        <ul style="margin: 0; padding-left: 20px;">
            {cultural_items_html}
        </ul>
    </div>
    
    <!-- 3. Monitoring Protocol -->
    <div style="background-color: {palette['monitor_bg']}; border-left: 5px solid {palette['monitor_border']}; border-radius: 8px; padding: 14px 16px;">
        <div style="font-size: 0.82rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.6px; color: {palette['monitor_label']}; margin-bottom: 6px;">
            🔍 Monitoring & Scouting Protocol:
        </div>
        <p style="font-size: 0.95rem; color: {palette['monitor_text']}; margin: 0; line-height: 1.5;">
            {treatment['monitoring']}
        </p>
    </div>
</div>
""").strip()

    if hasattr(st, "html"):
        st.html(card_html)
    else:
        st.markdown(card_html, unsafe_allow_html=True)


# ==============================================================================
# UI Component: Sidebar
# ==============================================================================
def render_sidebar(is_demo: bool, load_error: str):
    with st.sidebar:
        # Authentic Coffee Leaf Foliage Photo
        sidebar_img_path = Path(__file__).resolve().parent / "assets" / "coffee_leaf_sidebar.jpg"
        if sidebar_img_path.exists():
            st.image(
                str(sidebar_img_path),
                caption="Robusta (Coffea canephora) Foliar Specimen",
                use_container_width=True
            )
        else:
            st.image(
                "https://images.unsplash.com/photo-1587734195503-904fca47e0e9?auto=format&fit=crop&w=600&q=80",
                caption="Robusta (Coffea canephora) Foliar Canopy",
                use_container_width=True
            )
        st.title("🌿 LeafGuard AI Surveillance")
        st.markdown(
            "Operational AI diagnostics for **Robusta coffee leaves (*Coffea canephora*)**, "
            "engineered for agronomists, plantation scouts, and pathology labs."
        )

        st.divider()
        st.subheader("📡 Neural Diagnostic Engine")
        if is_demo:
            st.warning("⚠️ **DEMO MODE (No Weights File)**")
            st.caption(
                "Weights file (`coffee_disease_model.keras`) not located. "
                "Simulated predictions active for testing."
            )
            if load_error:
                with st.expander("Technical Trace"):
                    st.code(load_error, language="text")
        else:
            st.success("🟢 **PRODUCTION MODEL ACTIVE**")
            st.caption("MobileNetV2 neural backbone loaded in memory. Hardware accelerated inference ready.")

        st.divider()
        st.caption("Robusta LeafGuard AI • v2.4 • Production Foliar Surveillance")


# ==============================================================================
# Main Application Flow
# ==============================================================================
def main():
    model, is_demo, load_error = load_disease_model()
    class_to_idx, idx_to_class = load_class_indices()

    render_sidebar(is_demo, load_error)

    # Enterprise Botanical Hero Header
    st.markdown(
        """
        <div class="leaf-hero-container">
            <div class="leaf-hero-badge">🍃 Agricultural AI System • Foliar Diagnostic Suite</div>
            <div class="leaf-hero-title">Robusta Coffee Leaf Disease Diagnosis AI</div>
            <div class="leaf-hero-subtitle">
                Enterprise foliar surveillance, optical quality assessment, and actionable agronomic 
                Integrated Pest Management (IPM) prescriptions for Robusta (<em>Coffea canephora</em>) leaves.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # File Uploader
    uploaded_files = st.file_uploader(
        "Upload Robusta Leaf Photographs (Single or Batch)",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        help="Upload close-up photos of Robusta leaves showing upper or lower surface symptoms."
    )

    if not uploaded_files:
        return

    st.markdown(f"### 📋 Diagnostic Reports ({len(uploaded_files)} Leaf Sample{'s' if len(uploaded_files) > 1 else ''})")

    # Process each uploaded leaf sample
    for idx, uploaded_file in enumerate(uploaded_files):
        st.markdown("---")
        col_img, col_diag = st.columns([1, 1.35], gap="large")

        # 1. Load & Verify PIL Image
        try:
            image = Image.open(uploaded_file)
            image.verify()
            image = Image.open(uploaded_file)
            image_name = uploaded_file.name
        except Exception as e:
            with col_img:
                st.error(f"❌ Corrupt or unreadable leaf image: {uploaded_file.name}")
                st.caption(f"Reason: {str(e)}")
            continue

        # Optical Quality Assessment
        opt_quality = assess_leaf_image_quality(image)

        with col_img:
            st.image(image, caption=f"Foliar Specimen: {image_name}", use_container_width=True)
            
            # Optical Quality Box
            sharpness_icon = "🟢" if opt_quality["is_sharp"] else "🟡"
            res_icon = "🟢" if opt_quality["is_adequate_res"] else "🟡"
            foliar_icon = "🟢" if opt_quality["is_valid_leaf"] else "🔴"
            st.markdown(
                f"""
                <div class="optical-card">
                    <strong>🔍 Optical Inspection:</strong><br>
                    • Dimensions: {opt_quality['width']} × {opt_quality['height']} px ({res_icon} {'Optimal' if opt_quality['is_adequate_res'] else 'Low Resolution'})<br>
                    • Focus / Clarity: {sharpness_icon} {'Sharp Focus' if opt_quality['is_sharp'] else 'Slight Blur / Soft Focus'}<br>
                    • Foliar Botanical Tissue: {foliar_icon} {opt_quality['foliar_pct']:.1f}% ({'Valid Leaf Tissue' if opt_quality['is_valid_leaf'] else 'Non-Leaf Target'})
                </div>
                """,
                unsafe_allow_html=True,
            )

        # 2. Botanical Foliar Gate (Validate genuine leaf before neural inference)
        if not opt_quality["is_valid_leaf"]:
            with col_diag:
                st.error("🚫 **NON-LEAF IMAGE DETECTED**")
                st.markdown(
                    f"""
                    <div style="background-color: #fef2f2; border: 2.5px solid #ef4444; border-radius: 14px; padding: 22px; color: #991b1b; margin-top: 10px;">
                        <div style="font-size: 1.2rem; font-weight: 800; margin-bottom: 8px; color: #b91c1c;">
                            ⚠️ Not a Recognized Coffee Leaf
                        </div>
                        <p style="font-size: 0.98rem; margin: 0 0 14px 0; color: #7f1d1d; line-height: 1.55;">
                            The uploaded specimen does not exhibit the biochemical color spectrum or cellular chlorophyll signatures 
                            typical of botanical coffee leaves.
                        </p>
                        <div style="font-size: 0.88rem; background: #fee2e2; border-left: 4px solid #ef4444; padding: 12px 16px; border-radius: 8px; color: #991b1b; line-height: 1.5;">
                            • <strong>Detected Foliar Pigment:</strong> {opt_quality['foliar_pct']:.1f}% (Minimum required: 18.0%)<br>
                            • <strong>Chlorophyll Index:</strong> {opt_quality['green_pct']:.1f}%<br>
                            • <strong>Required Action:</strong> Please upload a genuine, close-up photograph of a Robusta coffee leaf.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            continue

        # 3. Run Neural Inference
        with col_diag:
            with st.spinner("Executing neural foliar scan..."):
                pred_class, confidence, probs, latency_ms = predict_disease(image, model, is_demo, idx_to_class)

            meta = CLASS_METADATA.get(pred_class, CLASS_METADATA["healthy"])
            conf_percent = confidence * 100.0

            # Diagnostic Header
            st.markdown(
                f"""
                <div style="display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px; margin-bottom: 12px;">
                    <span class="badge-chip {meta['badge_class']}">{meta['badge']}</span>
                    <div>
                        <span style="font-size: 1.35rem; font-weight: 800;">
                            Confidence: <span style="color: {'#16a34a' if conf_percent >= 80 else '#d97706' if conf_percent >= 60 else '#dc2626'};">{conf_percent:.1f}%</span>
                        </span>
                        <span style="font-size: 0.85rem; color: #64748b; margin-left: 8px;">({latency_ms:.1f} ms)</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Pathogen & Threat Level
            st.markdown(
                f"""
                <div style="margin-bottom: 10px;">
                    <span style="font-weight: 700; color: #334155;">Pathogen / Agent:</span> <em>{meta['scientific_name']}</em><br>
                    <span style="font-weight: 700; color: #334155;">Threat Level:</span> 
                    <strong style="color: {meta['threat_color']};">{meta['threat_level']}</strong>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(f"<p style='font-size: 0.95rem; line-height: 1.5; color: #334155;'>{meta['summary']}</p>", unsafe_allow_html=True)

            # Low Confidence Alert
            if confidence < CONFIDENCE_THRESHOLD_WARNING:
                st.warning(
                    f"⚠️ **Ambiguous Foliar Diagnostic Alert ({conf_percent:.1f}%)**: The prediction is below the 60% confidence threshold. "
                    "Possible causes: indirect lighting, heavy camera glare, or atypical co-infections. "
                    "Capture a sharp, diffuse-lit macro photo or consult a certified coffee extension pathologist.",
                    icon="⚠️"
                )

            # Probability Breakdown
            st.markdown("##### 📊 Pathology Probability Spectrum:")
            for c_name in ["healthy", "rust", "mites"]:
                c_prob = probs.get(c_name, 0.0)
                pct = c_prob * 100.0
                st.markdown(
                    f"""
                    <div class="prob-row">
                        <span>{CLASS_METADATA[c_name]['badge']}</span>
                        <span>{pct:.1f}%</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.progress(float(min(max(c_prob, 0.0), 1.0)))

            # Agronomic Prescription
            render_prescription_card(meta)

            # Export Official Diagnostic Field Report
            report_text = f"""ROBUSTA COFFEE LEAF PATHOLOGY REPORT
======================================================
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Specimen: {image_name}
Target Host: Coffea canephora (Robusta Coffee Leaf)

DIAGNOSIS RESULT:
- Predicted Status: {meta['display_name']}
- Pathogen/Agent: {meta['scientific_name']}
- Diagnostic Confidence: {conf_percent:.2f}%
- Inference Latency: {latency_ms:.2f} ms
- Threat Level: {meta['threat_level']}

PROBABILITY BREAKDOWN:
- Healthy Leaf: {probs.get('healthy', 0.0)*100:.2f}%
- Coffee Leaf Rust: {probs.get('rust', 0.0)*100:.2f}%
- Red Spider Mites: {probs.get('mites', 0.0)*100:.2f}%

AGRONOMIC PRESCRIPTION:
[Immediate Action]
{meta['treatment']['immediate']}

[Cultural & Canopy Management]
{chr(10).join(f"- {step}" for step in meta['treatment']['cultural'])}

[Monitoring Protocol]
{meta['treatment']['monitoring']}
======================================================
Robusta LeafGuard AI System
"""
            st.download_button(
                label=f"📥 Export Official Diagnostic Report ({image_name})",
                data=report_text,
                file_name=f"leaf_report_{Path(image_name).stem}.txt",
                mime="text/plain",
                key=f"dl_{idx}_{image_name}"
            )


if __name__ == "__main__":
    main()
