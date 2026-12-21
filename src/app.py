"""SceneVision AI — Streamlit front end.

Same model, same transform, same prediction path as before; the interface
around them is new. Drop this file in place of the existing one.
"""

import html
import inspect

import streamlit as st
import torch

from PIL import Image
from pathlib import Path
from torchvision import transforms

from model import create_model


# ==========================================
# 1. Configuration
# ==========================================

st.set_page_config(
    page_title="SceneVision AI",
    layout="wide",
    initial_sidebar_state="expanded"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pth"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Display names only. The classes used for a prediction always come from the
# checkpoint, exactly as before.
SCENE_CLASSES = [
    "buildings",
    "forest",
    "glacier",
    "mountain",
    "sea",
    "street"
]

TEST_ACCURACY = "88.37%"
MACRO_F1 = "88.56%"

ACCENT = "#C0451F"


# ==========================================
# 2. Styling
# ==========================================

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

    :root {
        --paper: #F5F3EE;
        --surface: #FFFFFF;
        --ink: #17161A;
        --muted: #6E6A62;
        --line: #E1DCD2;
        --accent: #C0451F;
        --mono: 'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
    }

    /* Keep this off anything with an icon font: Streamlit's Material icon
       spans carry st-* classes and must keep their own font-family. */
    html, body, .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }

    .stApp {
        background: var(--paper);
        color: var(--ink);
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }

    #MainMenu, footer, [data-testid="stStatusWidget"],
    [data-testid="stToolbar"], [data-testid="stAppDeployButton"] {
        visibility: hidden;
    }

    .block-container {
        padding-top: 3.4rem;
        padding-bottom: 2.5rem;
        max-width: 1160px;
    }

    /* ---------- sidebar ---------- */

    [data-testid="stSidebar"] {
        background: #EFECE4;
        border-right: 1px solid var(--line);
    }

    [data-testid="stSidebarUserContent"] {
        padding: 2.2rem 1.4rem 2rem;
    }

    .sv-side-brand {
        font-size: 17px;
        font-weight: 600;
        letter-spacing: -0.02em;
        color: var(--ink);
    }

    .sv-side-sub {
        font-family: var(--mono);
        font-size: 10px;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        color: var(--muted);
        margin-top: 6px;
    }

    .sv-side-block {
        margin-top: 28px;
    }

    .sv-side-label {
        font-family: var(--mono);
        font-size: 10px;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        color: var(--muted);
        margin-bottom: 8px;
    }

    .sv-side-row {
        display: flex;
        justify-content: space-between;
        gap: 14px;
        padding: 8px 0;
        border-bottom: 1px solid var(--line);
        font-size: 12.5px;
        color: var(--ink);
    }

    .sv-side-row .k {
        color: var(--muted);
    }

    .sv-side-row .v {
        font-family: var(--mono);
        font-size: 11.5px;
        white-space: nowrap;
    }

    .sv-side-row .v.warn {
        color: var(--accent);
    }

    .sv-side-foot {
        margin-top: 30px;
        font-family: var(--mono);
        font-size: 10px;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: #A29C90;
    }

    /* ---------- hero ---------- */

    .sv-hero {
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        gap: 56px;
        padding-bottom: 34px;
        border-bottom: 1px solid var(--line);
    }

    .sv-eyebrow {
        display: flex;
        align-items: center;
        gap: 12px;
        font-family: var(--mono);
        font-size: 10.5px;
        letter-spacing: 0.18em;
        text-transform: uppercase;
        color: var(--muted);
    }

    .sv-eyebrow::before {
        content: "";
        width: 26px;
        height: 1px;
        background: var(--accent);
        display: inline-block;
    }

    .sv-title {
        font-size: 62px;
        line-height: 1;
        letter-spacing: -0.038em;
        font-weight: 600;
        margin: 20px 0 0;
        color: var(--ink);
    }

    .sv-lede {
        font-size: 14.5px;
        line-height: 1.65;
        color: var(--muted);
        max-width: 52ch;
        margin: 18px 0 0;
    }

    .sv-stats {
        display: flex;
        gap: 38px;
        padding-bottom: 4px;
    }

    .sv-stat-label {
        font-family: var(--mono);
        font-size: 10px;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: var(--muted);
    }

    .sv-stat-value {
        font-family: var(--mono);
        font-size: 25px;
        letter-spacing: -0.02em;
        color: var(--ink);
        margin-top: 8px;
    }

    /* ---------- section headers ---------- */

    .sv-section {
        display: flex;
        align-items: baseline;
        gap: 16px;
        margin: 38px 0 16px;
    }

    .sv-step {
        font-family: var(--mono);
        font-size: 10.5px;
        letter-spacing: 0.16em;
        color: var(--accent);
    }

    .sv-section-title {
        font-size: 15px;
        font-weight: 600;
        letter-spacing: -0.01em;
        color: var(--ink);
    }

    .sv-section-note {
        font-size: 12.5px;
        color: var(--muted);
        margin-left: auto;
    }

    /* ---------- widgets ---------- */

    [data-testid="stWidgetLabel"] p {
        font-family: var(--mono);
        font-size: 10px;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        color: var(--muted);
    }

    [data-testid="stFileUploaderDropzone"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 20px 22px;
        transition: border-color 0.18s ease;
    }

    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: var(--accent);
    }

    [data-testid="stFileUploaderDropzoneInstructions"] span {
        font-size: 13.5px;
        color: var(--ink);
    }

    [data-testid="stFileUploaderDropzoneInstructions"] small {
        font-size: 11.5px;
        color: var(--muted);
    }

    [data-testid="stFileUploaderDropzone"] button,
    [data-testid="stFileUploader"] button {
        background: var(--ink);
        color: #FFFFFF;
        border: 1px solid var(--ink);
        border-radius: 8px;
        padding: 0.5rem 0.95rem;
        font-family: var(--mono);
        font-size: 10.5px;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }

    [data-testid="stFileUploaderDropzone"] button:hover,
    [data-testid="stFileUploader"] button:hover {
        background: var(--accent);
        border-color: var(--accent);
        color: #FFFFFF;
    }

    [data-testid="stFileUploaderFile"] {
        font-size: 12px;
    }

    div.stButton > button {
        width: 100%;
        background: var(--ink);
        color: #FFFFFF;
        border: 1px solid var(--ink);
        border-radius: 10px;
        padding: 0.82rem 1.2rem;
        font-family: var(--mono);
        font-size: 11px;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        font-weight: 500;
        transition: background 0.18s ease, border-color 0.18s ease;
    }

    div.stButton > button:hover {
        background: #2C2B31;
        border-color: #2C2B31;
        color: #FFFFFF;
    }

    div.stButton > button:focus:not(:active) {
        box-shadow: none;
        outline: none;
    }

    [data-testid="stImage"] img {
        border-radius: 12px;
        border: 1px solid var(--line);
        display: block;
    }

    [data-testid="stSpinner"] p {
        font-family: var(--mono);
        font-size: 11.5px;
        letter-spacing: 0.08em;
        color: var(--muted);
    }

    /* ---------- content blocks ---------- */

    .sv-empty {
        display: flex;
        justify-content: space-between;
        gap: 56px;
        align-items: flex-start;
        padding: 38px 0 40px;
        border-top: 1px solid var(--line);
        border-bottom: 1px solid var(--line);
    }

    .sv-empty-title {
        font-size: 27px;
        letter-spacing: -0.025em;
        font-weight: 600;
        margin: 0 0 10px;
        color: var(--ink);
    }

    .sv-empty-text {
        font-size: 13.5px;
        line-height: 1.7;
        color: var(--muted);
        max-width: 50ch;
        margin: 0;
    }

    .sv-chips {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        max-width: 300px;
    }

    .sv-chip {
        font-family: var(--mono);
        font-size: 10.5px;
        letter-spacing: 0.06em;
        padding: 6px 11px;
        border: 1px solid var(--line);
        border-radius: 999px;
        color: var(--muted);
        background: var(--surface);
    }

    .sv-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 18px;
        margin-top: 12px;
        font-family: var(--mono);
        font-size: 10.5px;
        letter-spacing: 0.06em;
        color: var(--muted);
    }

    .sv-verdict {
        margin-top: 20px;
        padding-bottom: 22px;
        border-bottom: 1px solid var(--line);
    }

    .sv-verdict-label {
        font-family: var(--mono);
        font-size: 10px;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        color: var(--muted);
    }

    .sv-verdict-class {
        font-size: 46px;
        line-height: 1.05;
        letter-spacing: -0.035em;
        font-weight: 600;
        margin: 10px 0 18px;
        color: var(--ink);
    }

    .sv-verdict-row {
        display: flex;
        align-items: baseline;
        gap: 12px;
    }

    .sv-verdict-num {
        font-family: var(--mono);
        font-size: 34px;
        letter-spacing: -0.02em;
        color: var(--ink);
    }

    .sv-verdict-unit {
        font-family: var(--mono);
        font-size: 15px;
        color: var(--muted);
        margin-left: 2px;
    }

    .sv-verdict-note {
        font-size: 12.5px;
        color: var(--muted);
    }

    .sv-verdict-note b {
        font-weight: 500;
        color: var(--ink);
    }

    .sv-chart-head {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        margin: 26px 0 12px;
    }

    .sv-chart-title {
        font-size: 13px;
        font-weight: 600;
        color: var(--ink);
    }

    .sv-chart-note {
        font-family: var(--mono);
        font-size: 10px;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: var(--muted);
    }

    .sv-idle {
        font-size: 13px;
        line-height: 1.6;
        color: var(--muted);
        padding: 16px 0 2px;
    }

    .sv-error {
        border-left: 2px solid var(--accent);
        background: #FBF1EC;
        padding: 16px 18px;
        border-radius: 0 10px 10px 0;
    }

    .sv-error-title {
        font-size: 13.5px;
        font-weight: 600;
        color: #7A3A22;
    }

    .sv-error-body {
        font-family: var(--mono);
        font-size: 11.5px;
        line-height: 1.6;
        color: #8A4A30;
        margin-top: 8px;
        word-break: break-word;
    }

    .sv-error-hint {
        font-size: 12.5px;
        line-height: 1.6;
        color: #8A4A30;
        margin-top: 10px;
    }

    .sv-footer {
        margin-top: 60px;
        padding-top: 18px;
        border-top: 1px solid var(--line);
        display: flex;
        justify-content: space-between;
        gap: 24px;
        font-family: var(--mono);
        font-size: 10px;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: #A29C90;
    }

    @media (max-width: 900px) {
        .sv-hero, .sv-empty {
            flex-direction: column;
            align-items: flex-start;
            gap: 26px;
        }
        .sv-title {
            font-size: 44px;
        }
        .sv-stats {
            gap: 26px;
        }
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. Image Transformation
# ==========================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================
# 4. Model Loading
# ==========================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    classes = checkpoint["classes"]

    model = create_model(
        num_classes=len(classes)
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    return model, classes, checkpoint


# ==========================================
# 5. Prediction Function
# ==========================================

def predict_image(image, model):

    image_tensor = transform(image).unsqueeze(0)
    image_tensor = image_tensor.to(DEVICE)

    with torch.inference_mode():

        outputs = model(image_tensor)

        probabilities = torch.softmax(
            outputs, dim=1
        )[0]

    confidence, predicted = torch.max(
        probabilities, dim=0
    )

    return (
        predicted.item(),
        confidence.item(),
        probabilities.cpu().tolist()
    )


# ==========================================
# 6. Presentation helpers
# ==========================================

def probability_chart(classes, probabilities):

    rows = sorted(
        zip(classes, probabilities),
        key=lambda item: item[1],
        reverse=True
    )

    label_w, plot_w, value_w = 76, 250, 50
    row_h = 32
    pad_top = 6
    width = label_w + plot_w + value_w
    height = pad_top + row_h * len(rows) + 24

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" '
        f'role="img" aria-label="Probability for each class">'
    ]

    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):

        x = label_w + plot_w * tick
        anchor = "start" if tick == 0 else (
            "end" if tick == 1.0 else "middle"
        )

        parts.append(
            f'<line x1="{x:.1f}" y1="{pad_top}" x2="{x:.1f}" '
            f'y2="{pad_top + row_h * len(rows)}" '
            f'stroke="#E1DCD2" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{height - 6}" '
            f'font-family="IBM Plex Mono, monospace" font-size="9" '
            f'fill="#A29C90" text-anchor="{anchor}">'
            f'{int(tick * 100)}%</text>'
        )

    for index, (name, probability) in enumerate(rows):

        y = pad_top + index * row_h
        bar_y = y + (row_h - 10) / 2
        middle = y + row_h / 2 + 4
        top = index == 0

        bar_fill = ACCENT if top else "#C7C2B8"
        text_fill = "#17161A" if top else "#6E6A62"
        weight = "600" if top else "400"

        parts.append(
            f'<rect x="{label_w}" y="{bar_y:.1f}" width="{plot_w}" '
            f'height="10" rx="2" fill="#EFECE5"/>'
        )
        parts.append(
            f'<rect x="{label_w}" y="{bar_y:.1f}" '
            f'width="{max(2.0, plot_w * float(probability)):.1f}" '
            f'height="10" rx="2" fill="{bar_fill}"/>'
        )
        parts.append(
            f'<text x="{label_w - 9}" y="{middle:.1f}" '
            f'font-family="Inter, sans-serif" font-size="11.5" '
            f'font-weight="{weight}" fill="{text_fill}" '
            f'text-anchor="end">{html.escape(name.title())}</text>'
        )
        parts.append(
            f'<text x="{label_w + plot_w + 10}" y="{middle:.1f}" '
            f'font-family="IBM Plex Mono, monospace" font-size="11" '
            f'fill="{text_fill}">{probability * 100:.1f}%</text>'
        )

    parts.append("</svg>")

    return "".join(parts)


def verdict_block(result):

    classes = result["classes"]
    probabilities = result["probabilities"]

    ranked = sorted(
        zip(classes, probabilities),
        key=lambda item: item[1],
        reverse=True
    )

    runner_up = ""

    if len(ranked) > 1:

        runner_up = (
            '<div class="sv-verdict-note" style="margin-top:12px;">'
            'Next closest &nbsp;'
            f'<b>{html.escape(ranked[1][0].title())}</b> '
            f'&middot; {ranked[1][1] * 100:.1f}%'
            '</div>'
        )

    return f"""
    <div class="sv-verdict">
        <div class="sv-verdict-label">Predicted scene</div>
        <div class="sv-verdict-class">
            {html.escape(result["predicted"].title())}
        </div>
        <div class="sv-verdict-row">
            <div class="sv-verdict-num">
                {result["confidence"] * 100:.1f}<span class="sv-verdict-unit">%</span>
            </div>
            <div class="sv-verdict-note">confidence</div>
        </div>
        {runner_up}
    </div>
    """


def error_block(title, detail, hint=""):

    hint_html = (
        f'<div class="sv-error-hint">{hint}</div>' if hint else ""
    )

    return f"""
    <div class="sv-error">
        <div class="sv-error-title">{html.escape(title)}</div>
        <div class="sv-error-body">{html.escape(detail)}</div>
        {hint_html}
    </div>
    """


def footer():

    st.markdown(
        """
        <div class="sv-footer">
            <span>SceneVision AI &middot; Deep learning project</span>
            <span>PyTorch &middot; Torchvision &middot; Streamlit</span>
            <span>Version 1.0.0</span>
        </div>
        """,
        unsafe_allow_html=True
    )


def stretch(widget):
    """Column-filling width, spelled the way this Streamlit version wants it."""

    width = inspect.signature(widget).parameters.get("width")

    if width is not None and isinstance(width.default, str):
        return {"width": "stretch"}

    return {"use_container_width": True}


# ==========================================
# 7. Sidebar
# ==========================================

checkpoint_found = MODEL_PATH.exists()

with st.sidebar:

    st.markdown(
        f"""
        <div class="sv-side-brand">SceneVision AI</div>
        <div class="sv-side-sub">Scene classifier</div>

        <div class="sv-side-block">
            <div class="sv-side-label">Model</div>
            <div class="sv-side-row">
                <span class="k">Architecture</span>
                <span class="v">EfficientNetB0</span>
            </div>
            <div class="sv-side-row">
                <span class="k">Framework</span>
                <span class="v">PyTorch</span>
            </div>
            <div class="sv-side-row">
                <span class="k">Input</span>
                <span class="v">224 &times; 224</span>
            </div>
            <div class="sv-side-row">
                <span class="k">Classes</span>
                <span class="v">{len(SCENE_CLASSES)}</span>
            </div>
            <div class="sv-side-row">
                <span class="k">Device</span>
                <span class="v">{str(DEVICE).upper()}</span>
            </div>
        </div>

        <div class="sv-side-block">
            <div class="sv-side-label">Performance</div>
            <div class="sv-side-row">
                <span class="k">Test accuracy</span>
                <span class="v">{TEST_ACCURACY}</span>
            </div>
            <div class="sv-side-row">
                <span class="k">Macro F1-score</span>
                <span class="v">{MACRO_F1}</span>
            </div>
        </div>

        <div class="sv-side-block">
            <div class="sv-side-label">Checkpoint</div>
            <div class="sv-side-row">
                <span class="k">best_model.pth</span>
                <span class="v{' warn' if not checkpoint_found else ''}">
                    {"missing" if not checkpoint_found else "ready"}
                </span>
            </div>
        </div>

        <div class="sv-side-foot">Version 1.0.0</div>
        """,
        unsafe_allow_html=True
    )


# ==========================================
# 8. Header
# ==========================================

st.markdown(
    f"""
    <div class="sv-hero">
        <div>
            <div class="sv-eyebrow">Deep learning &middot; EfficientNetB0</div>
            <h1 class="sv-title">SceneVision AI</h1>
            <p class="sv-lede">
                Upload a landscape or urban photograph. The model reads it and
                returns the scene category, a confidence score, and the full
                probability across all six classes.
            </p>
        </div>
        <div class="sv-stats">
            <div>
                <div class="sv-stat-label">Test accuracy</div>
                <div class="sv-stat-value">{TEST_ACCURACY}</div>
            </div>
            <div>
                <div class="sv-stat-label">Macro F1</div>
                <div class="sv-stat-value">{MACRO_F1}</div>
            </div>
            <div>
                <div class="sv-stat-label">Classes</div>
                <div class="sv-stat-value">{len(SCENE_CLASSES)}</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# ==========================================
# 9. Image Upload
# ==========================================

st.markdown(
    """
    <div class="sv-section">
        <div class="sv-step">01</div>
        <div class="sv-section-title">Upload an image</div>
        <div class="sv-section-note">One image at a time</div>
    </div>
    """,
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Image to classify",
    type=["jpg", "jpeg", "png"],
    help="Supported formats: JPG, JPEG and PNG",
    label_visibility="collapsed"
)


# ==========================================
# 10. Empty state
# ==========================================

if uploaded_file is None:

    chips = "".join(
        f'<span class="sv-chip">{name.title()}</span>'
        for name in SCENE_CLASSES
    )

    st.markdown(
        f"""
        <div class="sv-empty">
            <div>
                <div class="sv-empty-title">Nothing analysed yet</div>
                <p class="sv-empty-text">
                    Add an image above to get started. Classification runs on
                    this machine with the trained EfficientNetB0 checkpoint;
                    nothing is sent to an outside service.
                </p>
            </div>
            <div>
                <div class="sv-side-label">Supported scenes</div>
                <div class="sv-chips">{chips}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    footer()

    st.stop()


# ==========================================
# 11. Image analysis
# ==========================================

try:

    image = Image.open(uploaded_file).convert("RGB")

except Exception as error:

    st.markdown(
        error_block(
            "This image could not be opened",
            str(error),
            "The file may be corrupt or not a real JPG/PNG. Try another image."
        ),
        unsafe_allow_html=True
    )

    footer()

    st.stop()


state_key = f"{uploaded_file.name}:{uploaded_file.size}"

image_col, result_col = st.columns([1, 1], gap="large")

with image_col:

    st.markdown(
        """
        <div class="sv-section">
            <div class="sv-step">02</div>
            <div class="sv-section-title">Input</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.image(image, **stretch(st.image))

    st.markdown(
        f"""
        <div class="sv-meta">
            <span>{image.width} &times; {image.height} px</span>
            <span>resized to 224 &times; 224 for the model</span>
        </div>
        """,
        unsafe_allow_html=True
    )

with result_col:

    st.markdown(
        """
        <div class="sv-section">
            <div class="sv-step">03</div>
            <div class="sv-section-title">Result</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    classify_clicked = st.button(
        "Classify image",
        type="primary",
        **stretch(st.button)
    )

    if classify_clicked:

        try:

            with st.spinner("Running inference with EfficientNetB0..."):

                model, classes, checkpoint = load_model()

                predicted_index, confidence, probabilities = (
                    predict_image(image, model)
                )

            st.session_state["sv_result"] = {
                "key": state_key,
                "predicted": classes[predicted_index],
                "confidence": confidence,
                "probabilities": probabilities,
                "classes": classes,
                "epoch": checkpoint.get("epoch")
            }
            st.session_state.pop("sv_error", None)

        except Exception as error:

            st.session_state.pop("sv_result", None)
            st.session_state["sv_error"] = {
                "key": state_key,
                "title": "The image could not be classified",
                "detail": f"{type(error).__name__}: {error}",
                "hint": (
                    f"Expected the checkpoint at {MODEL_PATH}. "
                    "Put best_model.pth there and run again."
                ) if isinstance(error, FileNotFoundError) else ""
            }

    result = st.session_state.get("sv_result")
    failure = st.session_state.get("sv_error")

    if result and result["key"] == state_key:

        st.markdown(verdict_block(result), unsafe_allow_html=True)

        st.markdown(
            """
            <div class="sv-chart-head">
                <div class="sv-chart-title">Class probabilities</div>
                <div class="sv-chart-note">softmax</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            probability_chart(
                result["classes"],
                result["probabilities"]
            ),
            unsafe_allow_html=True
        )

        epoch = result.get("epoch")
        epoch_text = (
            f"checkpoint epoch {epoch}" if epoch is not None
            else "checkpoint loaded"
        )

        st.markdown(
            f"""
            <div class="sv-meta">
                <span>{epoch_text}</span>
                <span>device {str(DEVICE).upper()}</span>
            </div>
            """,
            unsafe_allow_html=True
        )

    elif failure and failure["key"] == state_key:

        st.markdown(
            error_block(
                failure["title"],
                failure["detail"],
                failure["hint"]
            ),
            unsafe_allow_html=True
        )

    else:

        st.markdown(
            """
            <div class="sv-idle">
                The image is ready. Press the button above to run the
                classifier.
            </div>
            """,
            unsafe_allow_html=True
        )


# ==========================================
# 12. Footer
# ==========================================

footer()