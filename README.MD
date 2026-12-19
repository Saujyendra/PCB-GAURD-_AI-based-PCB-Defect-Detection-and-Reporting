# 🔬 PCB-Guard AI
### AI-Based PCB Defect Detection and Reporting

An AI-powered PCB inspection application that combines YOLO-based object detection and OpenCV image comparison to identify potential defects in Printed Circuit Boards (PCBs) and generate downloadable inspection reports.

---

## 📌 About the Project

Printed Circuit Boards (PCBs) are essential components of almost every electronic device. Even small defects can affect their performance and reliability.

**PCB-Guard AI** is a Python-based visual inspection application developed to make PCB defect identification easier and more efficient.

The application uses two complementary approaches:

- **YOLO (Deep Learning):** Identifies and localises trained PCB defect categories using an AI-based object detection model.
- **OpenCV (Image Processing):** Compares an inspected PCB image with a defect-free reference image and highlights visual differences.

The inspection results can be viewed through an interactive dashboard and exported as PDF and CSV reports.

---

## ✨ Key Features

- 🖼️ Upload PCB images for inspection.
- 🤖 AI-based PCB defect detection using YOLO.
- 🎯 Display defect labels, bounding boxes and confidence scores.
- 🔍 Compare inspected PCB images with golden reference images.
- 📊 Visualise possible defect regions and inspection results.
- 📄 Generate downloadable PDF inspection reports.
- 📁 Export inspection results in CSV format.
- 💻 Interactive dashboard built using Streamlit.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Interactive web application |
| YOLO (Ultralytics) | PCB defect detection |
| OpenCV | Image processing and comparison |
| NumPy | Image data handling |
| ReportLab | PDF report generation |
| CSV | Inspection result export |

---

## 🧠 How It Works

The application follows a simple inspection workflow:

1. **Image Upload:** The user uploads a PCB image for inspection.
2. **AI Detection:** The YOLO model processes the image and identifies trained defect categories.
3. **Reference Comparison:** OpenCV compares the test PCB with a golden reference image, if provided.
4. **Result Visualisation:** Detected defects and possible differences are highlighted on the dashboard.
5. **Report Generation:** The application generates downloadable PDF and CSV inspection reports.

---

## 🔍 Detection Approaches

### 1. YOLO-Based Defect Detection

The application uses a trained YOLO model to identify and locate PCB defects.

The model can display:
- Detected defect categories.
- Bounding boxes around detected regions.
- Confidence scores for predictions.

Examples of possible PCB defect categories include missing components, solder bridges and open traces, depending on the classes supported by the trained model.

### 2. OpenCV-Based Reference Comparison

The application uses image processing techniques to compare two PCB images.

The process includes:
- Image resizing.
- Grayscale conversion.
- Absolute image difference.
- Gaussian blurring.
- Thresholding.
- Morphological operations.
- Contour detection and highlighting.

This approach identifies visual differences that may require further inspection.

**Note:** A visual difference does not always indicate an actual defect. Lighting conditions, image alignment and camera angle can also cause differences.

---

## 📂 Dataset

PCB defect datasets from publicly available sources were explored during model development and experimentation.

Sources include:
- [DeepPCB Dataset](https://github.com/tangsanli5201/DeepPCB)
- [Kaggle PCB Datasets](https://www.kaggle.com/datasets)

Other PCB-related image resources may also be used.

The exact training dataset and class labels depend on the dataset used to train the YOLO model.

---

## 📁 Project Structure

```text
PCB-Guard-AI/
│
├── app.py
│
├── models/
│   └── pcb_defect.pt
│
├── images/
│   ├── pcb.jpg
│   ├── chip.jpg
│   └── inspection.jpg
│
├── requirements.txt
│
└── README.md
```

*The folder structure above is a suggested layout. Adjust it to match your actual project.*

---

## ⚙️ Installation and Setup

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Folder

```bash
cd PCB-Guard-AI
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 5: Add the YOLO Model

Place your trained model inside the `models` directory:

```text
models/pcb_defect.pt
```

### Step 6: Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

---

## 📦 Requirements

Your `requirements.txt` should include the packages used by your application. For example:

```text
streamlit
ultralytics
opencv-python-headless
numpy
pandas
Pillow
reportlab
```

Use compatible package versions based on your working environment.

---

## 📊 Outputs

PCB-Guard AI provides:

- Original PCB image.
- AI-annotated PCB image.
- Defect labels and confidence scores.
- Reference comparison output, when a reference image is supplied.
- Downloadable PDF inspection report.
- CSV inspection results.

---

## 🚀 Future Scope

PCB-Guard AI is an ongoing project, with opportunities for further development.

Planned improvements include:

- IoT integration for hardware-assisted PCB inspection.
- Camera-based image acquisition.
- Real-time PCB defect monitoring.
- Improved model performance using additional annotated datasets.
- Integration with automated inspection systems.

The long-term vision is to explore a more connected and automated PCB inspection solution.

---

## ⚠️ Limitations

- Detection performance depends on the quality and training of the YOLO model.
- The model can identify only the defect categories it has been trained to recognise.
- OpenCV image comparison may highlight harmless visual differences.
- Results should be reviewed before making final quality-control decisions.
- The current application is a prototype and is not yet a validated industrial inspection system.

---

## 👩‍💻 Project Status

**Currently in development.**

The current version focuses on AI-based defect detection, reference-image comparison, dashboard visualisation and inspection report generation.

IoT integration and hardware-assisted inspection are planned as future extensions.

---

## ❤️ Acknowledgement

This project represents an exploration of Artificial Intelligence, Computer Vision and practical engineering applications.

Special thanks to the open-source communities and publicly available PCB image resources that support learning and experimentation.

---

## 📜 License

This project is intended for educational and research purposes. Add an appropriate open-source license if you decide to distribute the source code publicly.

---

**PCB-Guard AI – Making PCB Inspection Smarter with AI and Computer Vision.** 🚀