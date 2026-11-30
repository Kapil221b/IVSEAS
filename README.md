# IVSEAS
## Intelligent Video Surveillance Event Analytics System

IVSEAS is an AI-assisted video surveillance prototype that processes video footage to detect and track objects, identify selected events, and provide a dashboard for reviewing surveillance activity.

The system combines computer vision, object tracking, face recognition, Automatic Number Plate Recognition (ANPR), and rule-based event analysis.

> **Project status:** Academic/software prototype. It is not intended to replace professional security systems or provide fully autonomous security decisions.

## Features

- **Object Detection:** Detects objects in video frames using YOLO.
- **Object Tracking:** Tracks detected objects across frames using ByteTrack.
- **Event Detection:** Identifies events such as virtual-boundary intrusion, exit events, and loitering using rule-based logic.
- **Face Recognition:** Compares detected faces against locally enrolled references.
- **Automatic Number Plate Recognition:** Detects vehicle number plates and extracts text using an OCR pipeline.
- **Vehicle-Owner Mismatch Analysis:** Uses approximate person–vehicle association to flag potential mismatches.
- **Restricted-Zone Monitoring:** Supports configurable polygonal restricted areas.
- **Event Logging:** Stores surveillance events in an SQLite database.
- **Evidence Review:** Provides event records and associated evidence through a Streamlit dashboard.

## Dashboard

The Streamlit dashboard provides the following sections:

| Section | Purpose |
|---|---|
| Camera Feed | Displays the processed video feed |
| Surveillance Events | Displays generated surveillance events |
| ANPR | Presents number-plate recognition results |
| Incident Timeline | Shows events chronologically |
| Evidence Review | Allows events to be reviewed |
| Restricted Zones | Configures polygonal restricted areas |
| Vehicle Registry | Manages registered vehicles and owners |
| Metrics Summary | Displays surveillance metrics |
| Engine Status | Shows system engine status |

## Screenshots

### Dashboard Overview
![IVSEAS Dashboard](screenshots/dashboard-overview.png)

### Event Monitoring
![Event Monitoring](screenshots/event-monitoring.png)

### Restricted Zone Manager
![Restricted Zone Manager](screenshots/restricted-zone-manager.png)

### Vehicle Owner Registry
![Vehicle Owner Registry](screenshots/vehicle-owner-registry.png)

## Technology Stack

- **Programming Language:** Python
- **Object Detection:** YOLO (Ultralytics)
- **Object Tracking:** ByteTrack
- **Video Processing:** OpenCV
- **Face Recognition:** InsightFace
- **Number-Plate Recognition:** YOLO, EasyOCR
- **Numerical Processing:** NumPy
- **Database:** SQLite
- **Dashboard:** Streamlit
- **Deep Learning Framework:** PyTorch

## Project Structure

```text
IVSEAS/
├── dashboard.py
├── enroll_faces.py
├── requirements.txt
├── README.md
│
├── scripts/
│   ├── __init__.py
│   ├── ai_engine.py
│   ├── alert_engine.py
│   ├── database.py
│   ├── event_engine.py
│   ├── face_recognition_engine.py
│   ├── restricted_zone_monitor.py
│   └── vehicle_mismatch_detector.py
│
└── anpr/
    └── anpr_engine.py
```

The project also requires model weights and locally generated application data. These are not included in the public repository.

## Installation and Setup

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd IVSEAS
```

Replace `<YOUR_REPOSITORY_URL>` with the URL of your GitHub repository.

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install PyTorch

Install a PyTorch version compatible with your system and hardware. Follow the official installation instructions:

https://pytorch.org/get-started/locally/

### 4. Install the remaining dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure model weights

The required model weights are not included in this repository.

Place the required weights in the locations expected by the application. In particular, the ANPR engine expects its license-plate detector at:

```text
anpr_models/license_plate_detector.pt
```

Check the model paths configured in the relevant engine files before running the application.

### 6. Run the dashboard

```bash
streamlit run dashboard.py
```

Streamlit will provide a local address in the terminal. Open that address in your browser.

## Face Enrollment

IVSEAS supports local face-reference enrollment through `enroll_faces.py`.

Use images only when you have appropriate permission and a legitimate purpose for processing them. The face database is generated locally and is intentionally excluded from this repository.

Consult the enrollment script's command-line options before use:

```bash
python enroll_faces.py --help
```

## Limitations

- Detection and recognition results depend on video quality, lighting, camera angle, model performance, and environmental conditions.
- Face recognition can produce false matches and missed matches. It should not be treated as definitive identity verification.
- Virtual boundaries and restricted zones use image-coordinate geometry and may require calibration for different camera views.
- Loitering and event detection depend on configured thresholds and rule-based logic.
- Person–vehicle association is approximate. Spatial overlap does not establish who was driving a vehicle.
- The system has not been established as a production-grade security solution.
- No quantified accuracy, precision, or recall claims are made in this repository.

## Privacy and Responsible Use

This project may process identifiable video footage, faces, and vehicle registration numbers.

- Use footage and reference images only with appropriate authorization.
- Do not publish personal images, face databases, surveillance footage, or private event records.
- Keep generated databases, evidence images, and local model files outside the public repository.
- Follow applicable privacy laws and institutional policies.
- Treat automated detections as indicators for human review, not as proof of wrongdoing.

## Disclaimer

IVSEAS is an academic software project developed for learning and demonstration purposes. Its outputs may be inaccurate or incomplete and should be independently reviewed before any consequential action is taken.
