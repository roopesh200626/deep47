# 🧠 Vision-Based Parkinson's Disease Early Screening
### Hand Tremor Analysis using MediaPipe + SVM

> A final-year project / research prototype for early-stage Parkinson's
> Disease risk classification from hand tremor captured via standard webcam.

---

## Project Overview

| Module | File | Description |
|--------|------|-------------|
| 1 | `module1_hand_tracking.py` | Webcam capture → 21 hand landmarks → fingertip CSV |
| 2 | `module2_feature_extraction.py` | FFT + time-domain features → labelled dataset |
| 3 | `module3_svm_model.py` | SVM training, evaluation, prediction |

---

## Folder Structure

```
parkinsons_project/
├── module1_hand_tracking.py
├── module2_feature_extraction.py
├── module3_svm_model.py
├── data/
│   ├── raw_data.csv          ← produced by Module 1
│   ├── features.csv          ← produced by Module 2
│   ├── confusion_matrix.png  ← produced by Module 3
│   └── pca_boundary.png      ← produced by Module 3
├── requirements.txt
└── README.md
```

---

## macOS Setup (M1/M2/M3 + Intel)

### 1 – Prerequisites
- Python 3.10 or later  
- A working webcam (built-in or USB)  
- macOS: grant Terminal **Camera** access in  
  `System Settings → Privacy & Security → Camera`

### 2 – Create virtual environment

```bash
cd parkinsons_project
python3 -m venv venv
source venv/bin/activate
```

### 3 – Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Apple Silicon note:** `mediapipe` has native ARM wheels since v0.10.
> If you see an error, try `pip install mediapipe --pre`.

---

## How to Run

### Step 1 – Record tremor (10 seconds)

```bash
python module1_hand_tracking.py
```

- Show your dominant hand to the camera.  
- Recording starts automatically when a hand is detected.  
- A real-time motion graph appears (X and Y coordinates).  
- Data auto-saves to `data/raw_data.csv` after 10 seconds.  
- Press **Q** to quit early.

### Step 2 – Extract features

```bash
python module2_feature_extraction.py
```

- Reads `data/raw_data.csv` and prints extracted features.  
- Generates a synthetic 120-sample labelled dataset (60 Normal + 60 Parkinson's).  
- Saves `data/features.csv`.

### Step 3 – Train and evaluate SVM

```bash
python module3_svm_model.py
```

- Trains RBF-SVM on `features.csv`.  
- Prints accuracy, classification report, confusion matrix.  
- Predicts your real recording (if available) → prints result.  
- Saves `data/confusion_matrix.png` and `data/pca_boundary.png`.

---

## Sample Output

### Module 1
```
[INFO] Show your hand to the camera.
[INFO] Hand detected — recording started.
[INFO] 10s complete — saving data.
[OK] Saved 287 frames → data/raw_data.csv
```

### Module 2
```
── Extracted Features (real recording) ─────────────────
  mean_x                        = 0.524831
  mean_y                        = 0.603417
  std_x                         = 0.031245
  dominant_freq_x               = 1.342000
  power_ratio_tremor_x          = 0.048200
  ...

[OK] Saved 120 samples → data/features.csv
```

### Module 3
```
  Accuracy : 95.83%

  Classification Report:
               precision  recall  f1-score
  Normal           0.96    0.96      0.96
  Parkinson's      0.96    0.96      0.96

  Real recording result : Normal  (confidence: 94.2%)
```

---

## Features Explained

| Feature | Domain | Meaning |
|---------|--------|---------|
| `std_x / std_y` | Time | Spread of finger position — high in tremor |
| `amplitude_x / _y` | Time | Peak-to-peak displacement |
| `mean_velocity` | Time | Average fingertip speed |
| `mean_acceleration` | Time | Rate of velocity change |
| `dominant_freq_x` | Freq | Main oscillation frequency (Hz) |
| `power_ratio_tremor_x` | Freq | Energy fraction in 3–7 Hz (Parkinson band) |
| `spectral_entropy_x` | Freq | Randomness of frequency spectrum |

---

## Limitations & Disclaimer

⚠️ **This is a research prototype for educational purposes only.**  
It is **not a medical diagnostic tool** and should not replace professional  
neurological evaluation. The synthetic dataset is for demonstration;  
real deployment requires clinically annotated multi-subject recordings.

---

## Technologies Used

- **MediaPipe** – real-time hand landmark detection  
- **OpenCV** – webcam capture and UI  
- **NumPy / SciPy** – signal processing and FFT  
- **Pandas** – data handling  
- **scikit-learn** – SVM model, evaluation metrics  
- **Matplotlib** – live plotting and result visualisation  

---

*Built as a final-year engineering project. Resume-level, modular, and macOS-native.*
