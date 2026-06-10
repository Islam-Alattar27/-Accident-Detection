# 🚨 Real-Time Traffic Accident Detection

A deep learning pipeline that detects traffic accidents in video streams using a **CNN + GRU** architecture.  
Trained on the [Real-Time Traffic Accidents](https://www.kaggle.com/datasets/islamalattar/real-time-traffic-accidents) dataset on Kaggle.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-orange?logo=tensorflow)
![Accuracy](https://img.shields.io/badge/Val%20Accuracy-94%25-brightgreen)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

## 🎬 Demo
<img width="800" height="450" alt="accident_detection_demo" src="https://github.com/user-attachments/assets/3dd00c08-519a-40b1-a6d8-53b5eaaa1a63" />


---

## 📌 How It Works

```
Video frames
    │
    ▼
MobileNetV2 (CNN Feature Extractor)
    │  1280-D feature vector per frame
    ▼
Sliding Window (30 frames)
    │
    ▼
GRU Classifier
    │  accident probability
    ▼
Smoothing + Threshold → ⚠️ ACCIDENT / ✅ NORMAL
```

1. **Phase 1 — CNN Training**: MobileNetV2 is fine-tuned on traffic accident *images* to learn what accident frames look like.  
2. **Phase 2 — Feature Extraction**: The CNN (head removed) converts each video frame into a compact 1280-D feature vector.  
3. **Phase 3 — Sequence Modeling**: A GRU processes sliding windows of 30 consecutive feature vectors to capture temporal patterns.  
4. **Inference**: The pipeline runs frame-by-frame, smoothing predictions over 5 frames and requiring 2 consecutive alerts before raising an alarm.

---

## 📁 Project Structure

```
accident-detection/
├── notebooks/
│   └── acc-94-cnn-gru.ipynb        ← Full training notebook (run on Kaggle)
├── inference/
│   └── predict.py                  ← Standalone inference script
├── models/
│   ├── best_accident_model.keras   ← GRU model (main)         [Git LFS]
│   ├── cnn_feature_extractor.keras ← CNN without head          [Git LFS]
│   ├── cnn_classifier.keras        ← Full CNN classifier        [Git LFS]
│   └── final_lstm_model.keras      ← LSTM variant               [Git LFS]
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/accident-detection.git
cd accident-detection
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download models

Models are stored with **Git LFS**:
```bash
git lfs pull
```

Or download them manually from the [Releases](../../releases) page and place them inside `models/`.

### 4. Run inference on a video

```bash
python inference/predict.py \
  --video  path/to/your/video.mp4 \
  --output output_annotated.mp4
```

**Optional flags:**

| Flag | Default | Description |
|---|---|---|
| `--cnn` | `models/cnn_feature_extractor.keras` | Path to CNN model |
| `--gru` | `models/best_accident_model.keras` | Path to GRU model |
| `--threshold` | `0.75` | Accident probability threshold (0–1) |

---

## 📊 Results

| Metric | Value |
|---|---|
| Validation Accuracy | **94%** |
| Architecture | MobileNetV2 + GRU |
| Input | RGB video (any resolution) |
| Window Size | 30 frames |
| Training Platform | Kaggle (GPU P100) |

---

## 🗂️ Dataset

**[Real-Time Traffic Accidents](https://www.kaggle.com/datasets/islamalattar/real-time-traffic-accidents)**  
Two splits used during training:

- `Image/` — labeled frames (`accident` / `non-accident`) for CNN training  
- `car/` — full videos for GRU training  
- `car-test/` — held-out test videos

> The dataset is hosted on Kaggle. To reproduce training, upload the notebook to Kaggle and attach the dataset.

---

## 🔁 Reproducing Training

Open the notebook on Kaggle:

1. Go to [Kaggle](https://kaggle.com) → **Create Notebook**
2. Attach the dataset: `islamalattar/real-time-traffic-accidents`
3. Upload `notebooks/acc-94-cnn-gru.ipynb`
4. Enable **GPU accelerator** (P100 recommended)
5. Run all cells

---

## 🛠️ Tech Stack

- **TensorFlow / Keras** — model building & training  
- **MobileNetV2** — pretrained CNN backbone (ImageNet weights)  
- **GRU** — temporal sequence classifier  
- **OpenCV** — video I/O and frame preprocessing  
- **scikit-learn** — evaluation metrics  

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
