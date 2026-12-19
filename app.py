import csv
import io
import os
import re
from datetime import datetime
from xml.sax.saxutils import escape

import cv2
import numpy as np
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
from ultralytics import YOLO


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="PCB-Guard AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "pcb_defect.pt")
IMAGE_DIR = os.path.join(BASE_DIR, "images")
YOLO_IMGSZ = 512
MAX_SIDE = 1600  # large uploads are downscaled for speed


# =========================================================
# 2. COMPATIBILITY + HTML HELPERS
# =========================================================

def _streamlit_version():
    match = re.match(r"(\d+)\.(\d+)", st.__version__)
    return (int(match.group(1)), int(match.group(2))) if match else (0, 0)


# Newer Streamlit replaced use_container_width with width="stretch".
NEW_WIDTH_API = _streamlit_version() >= (1, 50)
STRETCH = {"width": "stretch"} if NEW_WIDTH_API else {"use_container_width": True}


def html_block(html):
    """Render raw HTML safely (strips indentation/blank lines so Markdown
    does not turn the HTML into a code block)."""
    cleaned = "\n".join(
        line.strip() for line in html.strip().splitlines() if line.strip()
    )
    st.markdown(cleaned, unsafe_allow_html=True)


# =========================================================
# 3. DASHBOARD STYLE  (light theme - readable on any browser)
# =========================================================

html_block("""
<style>
/* ---------- page ---------- */
.stApp {
    background: linear-gradient(180deg, #f5f9fe 0%, #e8f1fb 100%);
    color: #12263f;
}
[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1450px; padding-top: 2rem; padding-bottom: 3rem; }
h1, h2, h3, h4 { color: #0d2a4a !important; font-weight: 750 !important; }
p, label, li, span { color: #1f3a5a; }

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {
    background: #e3eefa;
    border-right: 1px solid #b7d2ee;
}
section[data-testid="stSidebar"] h1 { color: #0b6bcb !important; }

/* ---------- hero (self-contained dark banner, white text) ---------- */
.hero {
    background: linear-gradient(100deg, #06224a, #0b4f94);
    padding: 42px 35px;
    border: 1px solid #2686c9;
    border-radius: 22px;
    margin-bottom: 25px;
    box-shadow: 0 10px 30px rgba(11, 107, 203, 0.25);
}
.hero h1 { color: #ffffff !important; font-size: 42px; letter-spacing: 1px; margin-bottom: 12px; }
.hero p { color: #d6efff !important; font-size: 16px; margin-bottom: 10px; }
.status-label {
    display: inline-block;
    background: rgba(0, 220, 160, 0.15);
    color: #7dffd4 !important;
    border: 1px solid #20d9a0;
    padding: 8px 16px;
    border-radius: 30px;
    font-size: 12px;
    font-weight: bold;
    margin-top: 12px;
}

/* ---------- cards ---------- */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #ffffff;
    border: 1px solid #c9ddf1;
    border-radius: 16px;
    padding: 15px;
    box-shadow: 0 6px 20px rgba(13, 42, 74, 0.08);
}

/* ---------- buttons ---------- */
.stButton > button, .stDownloadButton > button {
    background: linear-gradient(110deg, #087bd7, #00a8dc);
    color: #ffffff !important;
    border: 1px solid #0b6bcb;
    border-radius: 11px;
    padding: 0.75rem 1.2rem;
    font-weight: 700;
    transition: all 0.25s ease;
}
.stButton > button p, .stDownloadButton > button p { color: #ffffff !important; }
.stButton > button:hover, .stDownloadButton > button:hover {
    background: linear-gradient(110deg, #005bb5, #0087b8);
    box-shadow: 0 0 16px rgba(0, 150, 220, 0.4);
}

/* ---------- uploader ---------- */
[data-testid="stFileUploader"] {
    background: #f3f9ff;
    border: 1px dashed #38a0e8;
    border-radius: 14px;
    padding: 15px;
}

/* ---------- metrics ---------- */
[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #c9ddf1;
    border-radius: 16px;
    padding: 20px;
    box-shadow: 0 4px 14px rgba(13, 42, 74, 0.07);
}
[data-testid="stMetricLabel"] p { color: #4a6584 !important; }
[data-testid="stMetricValue"] { color: #0b6bcb !important; font-weight: 800; }

[data-testid="stDataFrame"] { border: 1px solid #c9ddf1; border-radius: 12px; overflow: hidden; }
[data-testid="stImage"] img { border-radius: 13px; border: 1px solid #b7d2ee; }
[data-testid="stAlert"] { border-radius: 12px; }
hr { border-color: #c1d6ec; }

/* ---------- footer ---------- */
.footer {
    text-align: center;
    color: #4a6584;
    padding: 25px;
    font-size: 13px;
    border-top: 1px solid #c1d6ec;
    margin-top: 30px;
}
.footer p { color: #4a6584 !important; margin: 4px 0; }
.footer strong { color: #0b6bcb; font-size: 20px; }
</style>
""")


# =========================================================
# 4. IMAGE HELPERS
# =========================================================

def show_image(image, caption=None, **kwargs):
    st.image(image, caption=caption, **STRETCH, **kwargs)


def show_technology_image(local_name, image_url, caption):
    local_path = os.path.join(IMAGE_DIR, local_name)
    try:
        show_image(local_path if os.path.isfile(local_path) else image_url, caption)
    except Exception:
        st.info(f"📷 {caption}\n\nImage unavailable. Add it to the images folder.")


def read_image(uploaded_file):
    file_bytes = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read the image '{uploaded_file.name}'.")

    height, width = image.shape[:2]
    longest = max(height, width)
    if longest > MAX_SIDE:
        scale = MAX_SIDE / longest
        image = cv2.resize(
            image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA
        )
    return image


def to_rgb(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


# =========================================================
# 5. HEADER + TECHNOLOGY SHOWCASE
# =========================================================

html_block("""
<div class="hero">
<h1>🔬 PCB-GUARD AI</h1>
<p>NEXT-GENERATION PCB DEFECT DETECTION &amp; INTELLIGENT QUALITY INSPECTION</p>
<p>⚡ YOLO Deep Learning &nbsp;|&nbsp; 🔍 Computer Vision &nbsp;|&nbsp; 🧠 AI Classification</p>
<span class="status-label">● AI INSPECTION SYSTEM ONLINE</span>
</div>
""")

st.subheader("⚡ PCB FAULT DETECTION")

tech1, tech2, tech3 = st.columns(3, gap="large")
with tech1:
    show_technology_image(
        "pcb.jpg",
        "https://images.unsplash.com/photo-1518770660439-4636190af475",
        "Advanced Circuit Board Technology",
    )
with tech2:
    show_technology_image(
        "chip.jpg",
        "https://images.unsplash.com/photo-1591799264318-7e6ef8ddb7ea",
        "Semiconductor & Microchip Technology",
    )
with tech3:
    show_technology_image(
        "inspection.jpg",
        "https://images.unsplash.com/photo-1581091226825-a6a2a5aee158",
        "Industrial Inspection Technology",
    )

st.markdown("---")


# =========================================================
# 6. MODEL + ANALYSIS FUNCTIONS
# =========================================================

@st.cache_resource(show_spinner=False)
def load_model(model_path):
    return YOLO(model_path)


def reference_comparison(reference, inspection):
    """Return annotated image, difference map and list of changed regions."""
    height, width = inspection.shape[:2]
    reference = cv2.resize(reference, (width, height))

    ref_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    test_gray = cv2.cvtColor(inspection, cv2.COLOR_BGR2GRAY)

    difference = cv2.absdiff(ref_gray, test_gray)
    blurred = cv2.GaussianBlur(difference, (5, 5), 0)
    _, threshold = cv2.threshold(blurred, 35, 255, cv2.THRESH_BINARY)
    threshold = cv2.morphologyEx(threshold, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    contours, _ = cv2.findContours(
        threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    annotated = inspection.copy()
    regions = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 20:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 0, 255), 2)
            regions.append(
                {"x": x, "y": y, "width": w, "height": h, "area": round(area, 2)}
            )
    return annotated, difference, regions


def create_pdf_report(report_lines, detection_rows):
    buffer = io.BytesIO()
    document = SimpleDocTemplate(buffer, pagesize=A4)
    styles = getSampleStyleSheet()
    styles["Title"].textColor = colors.HexColor("#123568")

    elements = [
        Paragraph("PCB-GUARD AI - INSPECTION REPORT", styles["Title"]),
        Spacer(1, 20),
    ]

    for line in report_lines:
        elements.append(Paragraph(escape(str(line)), styles["BodyText"]))
        elements.append(Spacer(1, 8))

    if detection_rows:
        elements.append(Spacer(1, 10))
        elements.append(Paragraph("Detections", styles["Heading2"]))
        for index, row in enumerate(detection_rows, start=1):
            text = f"{index}. {row['Defect']} - confidence {row['Confidence']}"
            elements.append(Paragraph(escape(text), styles["BodyText"]))
            elements.append(Spacer(1, 4))

    document.build(elements)
    return buffer.getvalue()


def run_inspection(inspection_image, inspection_name, reference_image, model_path, confidence):
    """Run YOLO + optional reference comparison. Returns a results dict."""
    inspection_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    report_lines = [
        f"Inspection date: {inspection_time}",
        f"Inspection image: {inspection_name}",
    ]

    results = {
        "yolo_ran": False,
        "annotated_rgb": None,
        "detection_rows": [],
        "comparison_rgb": None,
        "difference": None,
        "regions": [],
        "has_reference": reference_image is not None,
    }

    # ---- YOLO detection ----
    if os.path.isfile(model_path):
        with st.spinner("Loading PCB YOLO model..."):
            model = load_model(model_path)

        with st.spinner("AI is analysing the PCB image..."):
            prediction = model.predict(
                source=inspection_image,
                conf=confidence,
                imgsz=YOLO_IMGSZ,
                verbose=False,
            )[0]

        results["yolo_ran"] = True
        results["annotated_rgb"] = to_rgb(prediction.plot())

        boxes = prediction.boxes
        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                class_id = int(box.cls[0].item())
                results["detection_rows"].append(
                    {
                        "Defect": prediction.names[class_id],
                        "Confidence": round(float(box.conf[0].item()), 4),
                    }
                )

        report_lines.append(f"YOLO detections: {len(results['detection_rows'])}")
        report_lines.append(f"Model used: {os.path.basename(model_path)}")
    else:
        report_lines.append("YOLO status: No PCB-specific model loaded.")

    # ---- Reference comparison ----
    if reference_image is not None:
        comparison, difference, regions = reference_comparison(
            reference_image, inspection_image
        )
        results["comparison_rgb"] = to_rgb(comparison)
        results["difference"] = difference
        results["regions"] = regions

        report_lines.append(f"Visual difference regions: {len(regions)}")
        for index, region in enumerate(regions, start=1):
            report_lines.append(
                f"Region {index}: x={region['x']}, y={region['y']}, "
                f"w={region['width']}, h={region['height']}, area={region['area']}"
            )

    report_lines += [
        f"YOLO confidence threshold: {confidence}",
        "Results depend on model training and image quality.",
        "Visual comparison is not confirmed defect classification.",
    ]

    results["pdf"] = create_pdf_report(report_lines, results["detection_rows"])

    if results["detection_rows"]:
        csv_buffer = io.StringIO()
        writer = csv.DictWriter(csv_buffer, fieldnames=["Defect", "Confidence"])
        writer.writeheader()
        writer.writerows(results["detection_rows"])
        results["csv"] = csv_buffer.getvalue()
    else:
        results["csv"] = None

    return results


# =========================================================
# 7. RESULT RENDERING
# =========================================================

def render_results(results):
    detection_rows = results["detection_rows"]
    regions = results["regions"]

    # ---- AI detection ----
    st.markdown("---")
    st.header("🤖 AI DEFECT DETECTION ENGINE")
    with st.container(border=True):
        if results["yolo_ran"]:
            if detection_rows:
                st.success(f"AI detected {len(detection_rows)} object(s).")
            else:
                st.info("No objects detected by the YOLO model.")
            show_image(results["annotated_rgb"], "YOLO AI Detection Output")
        else:
            st.warning(
                "PCB-specific YOLO model not found. Place your trained model at "
                "models/pcb_defect.pt to enable detection."
            )

    # ---- Reference comparison ----
    st.markdown("---")
    st.header("🔍 PCB REFERENCE COMPARISON")
    if results["has_reference"]:
        left, right = st.columns(2)
        with left:
            with st.container(border=True):
                st.subheader("🔴 Highlighted Differences")
                show_image(results["comparison_rgb"])
        with right:
            with st.container(border=True):
                st.subheader("⚡ Difference Map")
                show_image(results["difference"], clamp=True)

        st.metric("Visual Difference Regions", len(regions))
        st.caption(
            "These regions indicate visual differences, not confirmed PCB defects. "
            "Lighting, rotation, alignment and image quality can also cause differences."
        )
    else:
        st.info("Upload a defect-free reference image to enable visual comparison.")

    # ---- Analytics ----
    st.markdown("---")
    st.header("📊 INSPECTION ANALYTICS")
    m1, m2, m3 = st.columns(3)
    m1.metric("YOLO Detections", len(detection_rows))
    m2.metric("Visual Differences", len(regions))
    m3.metric("Inspection Status", "Completed")

    if detection_rows:
        st.subheader("📋 AI DETECTION DETAILS")
        st.dataframe(detection_rows, **STRETCH)

        counts = {}
        for row in detection_rows:
            counts[row["Defect"]] = counts.get(row["Defect"], 0) + 1
        st.bar_chart(counts)
    else:
        st.info(
            "No YOLO detections are available. "
            "This does not prove that the PCB is defect-free."
        )

    # ---- Downloads ----
    st.markdown("---")
    st.header("📥 DOWNLOAD INSPECTION REPORTS")
    with st.container(border=True):
        st.subheader("📄 PDF Inspection Report")
        st.download_button(
            "⬇ DOWNLOAD PDF REPORT",
            data=results["pdf"],
            file_name="PCB_Inspection_Report.pdf",
            mime="application/pdf",
            key="dl_pdf",
            **STRETCH,
        )
        if results["csv"]:
            st.download_button(
                "⬇ DOWNLOAD DETECTION CSV",
                data=results["csv"],
                file_name="PCB_Detection_Results.csv",
                mime="text/csv",
                key="dl_csv",
                **STRETCH,
            )

    st.success("PCB inspection workflow completed successfully!")


# =========================================================
# 8. SIDEBAR
# =========================================================

st.sidebar.title("⚙️ PCB FAULT DETECTION ")
st.sidebar.caption("Configure your AI inspection environment")
st.sidebar.markdown("---")

model_path = st.sidebar.text_input("YOLO Model Path", value=MODEL_PATH)

confidence = st.sidebar.slider(
    "Detection Confidence", min_value=0.10, max_value=0.90, value=0.25, step=0.05
)

st.sidebar.markdown("---")
st.sidebar.subheader("🧠 AI MODEL INFORMATION")

if os.path.isfile(model_path):
    st.sidebar.success("PCB YOLO Model Available")
else:
    st.sidebar.warning("YOLO Model Not Found")

st.sidebar.info(
    "A PCB-specific trained YOLO model is required for actual PCB defect classification."
)

st.sidebar.markdown("---")
st.sidebar.subheader("🔬 TECHNOLOGY")
st.sidebar.write("• YOLO Object Detection")
st.sidebar.write("• OpenCV Image Processing")
st.sidebar.write("• Deep Learning")
st.sidebar.write("• Visual Difference Analysis")
st.sidebar.markdown("---")
st.sidebar.caption("PCB-GUARD AI | PROTOTYPE VERSION")


# =========================================================
# 9. UPLOAD + WORKFLOW
# =========================================================

st.header("📤 PCB INSPECTION CENTER")
st.write(
    "Upload your PCB inspection image. You can also upload a defect-free reference image."
)

col1, col2 = st.columns(2, gap="large")

with col1:
    with st.container(border=True):
        st.subheader("🔬 Inspection Image")
        inspection_file = st.file_uploader(
            "Upload PCB inspection image", type=["jpg", "jpeg", "png"], key="inspection"
        )

with col2:
    with st.container(border=True):
        st.subheader("💠 Reference Image")
        reference_file = st.file_uploader(
            "Upload defect-free reference image", type=["jpg", "jpeg", "png"], key="reference"
        )

if inspection_file is not None:
    try:
        inspection_image = read_image(inspection_file)

        st.markdown("---")
        st.header("🖼️ IMAGE VISUALIZATION")
        with st.container(border=True):
            show_image(to_rgb(inspection_image), "Uploaded PCB Inspection Image")

        # Results are kept in session_state so they survive the rerun that
        # Streamlit triggers when a download button is clicked.
        run_key = (
            inspection_file.name,
            inspection_file.size,
            reference_file.name if reference_file else None,
            reference_file.size if reference_file else None,
            model_path,
            confidence,
        )

        if st.button("▶ START AI PCB INSPECTION", type="primary", key="start", **STRETCH):
            reference_image = read_image(reference_file) if reference_file else None
            st.session_state["results"] = run_inspection(
                inspection_image,
                inspection_file.name,
                reference_image,
                model_path,
                confidence,
            )
            st.session_state["run_key"] = run_key

        if st.session_state.get("run_key") == run_key and "results" in st.session_state:
            render_results(st.session_state["results"])
        elif "results" in st.session_state:
            st.info("Inputs changed — press START to run the inspection again.")

    except Exception as error:
        st.error(f"Inspection error: {error}")
else:
    st.session_state.pop("results", None)
    st.session_state.pop("run_key", None)
    st.info("👆 Upload a PCB inspection image to begin.")


# =========================================================
# 10. FOOTER
# =========================================================

html_block("""
<div class="footer">
<strong>🔬 PCB-GUARD AI</strong>
<p>Intelligent PCB Inspection &amp; Defect Analysis</p>
<p>Powered by YOLO | OpenCV | Deep Learning</p>
<p>Smart Electronics Quality Inspection System | Prototype Version</p>
</div>
""")