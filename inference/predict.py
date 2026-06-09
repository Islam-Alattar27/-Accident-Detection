"""
Real-Time Accident Detection — Inference Script
CNN (MobileNetV2) + GRU Pipeline
"""

import cv2
import numpy as np
import tensorflow as tf
from collections import deque
import time
import argparse
import os

# ── Configuration ─────────────────────────────────────────────────────────────
IMG_SIZE           = 224
WINDOW_SIZE        = 30        # frames fed to GRU at once
ACCIDENT_THRESHOLD = 0.75      # probability threshold for accident
SMOOTHING_WINDOW   = 5         # rolling-average window
CONSECUTIVE_ALERTS = 2         # consecutive hits needed to confirm accident

DEFAULT_CNN_PATH = "models/cnn_feature_extractor.keras"
DEFAULT_GRU_PATH = "models/best_accident_model.keras"
# ──────────────────────────────────────────────────────────────────────────────


def load_models(cnn_path: str, gru_path: str):
    print("🔧 Loading models...")
    cnn = tf.keras.models.load_model(cnn_path, compile=False)
    gru = tf.keras.models.load_model(gru_path, compile=False)
    print(f"   ✅ CNN output shape : {cnn.output_shape}")
    print(f"   ✅ GRU input  shape : {gru.input_shape}")
    return cnn, gru


def run_inference(
    video_path: str,
    output_path: str,
    cnn_model,
    gru_model,
    threshold: float = ACCIDENT_THRESHOLD,
):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"❌ Cannot open video: {video_path}")

    fps          = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    feature_buffer    = deque(maxlen=WINDOW_SIZE)
    prob_buffer       = deque(maxlen=SMOOTHING_WINDOW)
    consecutive_alerts = 0
    max_prob_seen      = 0.0
    accident_detected  = False
    frame_idx          = 0
    start_time         = time.time()

    print(f"\n🚀 Processing {total_frames} frames  |  threshold={threshold}\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        # ── Preprocess (matches training pipeline) ────────────────────────────
        img      = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
        img_norm = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # ── CNN Feature Extraction ────────────────────────────────────────────
        feat = cnn_model.predict(img_norm[np.newaxis, ...], verbose=0)[0]
        feature_buffer.append(feat)

        raw_prob = 0.0
        if len(feature_buffer) == WINDOW_SIZE:
            seq      = np.array(list(feature_buffer))[np.newaxis, ...]  # (1, 30, D)
            raw_prob = float(gru_model.predict(seq, verbose=0)[0][0])
            prob_buffer.append(raw_prob)
            max_prob_seen = max(max_prob_seen, raw_prob)

        smoothed_prob = float(np.mean(prob_buffer)) if prob_buffer else 0.0

        # ── Decision Logic ────────────────────────────────────────────────────
        if smoothed_prob >= threshold:
            consecutive_alerts += 1
        else:
            consecutive_alerts = 0

        confirmed = consecutive_alerts >= CONSECUTIVE_ALERTS
        if confirmed:
            accident_detected = True

        # ── Overlay ───────────────────────────────────────────────────────────
        status = "⚠️  ACCIDENT" if confirmed else "✅ NORMAL"
        color  = (0, 0, 255)  if confirmed else (0, 255, 0)

        cv2.putText(frame, f"{status}  |  Prob: {smoothed_prob*100:.1f}%",
                    (20, 40),  cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.putText(frame, f"Frame: {frame_idx}/{total_frames}  |  Thresh: {threshold}",
                    (20, 80),  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Alerts: {consecutive_alerts}/{CONSECUTIVE_ALERTS}  |  Max: {max_prob_seen*100:.1f}%",
                    (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        if confirmed:
            cv2.rectangle(frame, (0, 0), (width, height), (0, 0, 255), 4)

        out.write(frame)

        if frame_idx % 100 == 0:
            print(f"  Frame {frame_idx:>5}/{total_frames}  |  prob={smoothed_prob:.3f}  |  alerts={consecutive_alerts}")

    cap.release()
    out.release()

    elapsed = time.time() - start_time
    print(f"\n✅ Done!  Avg FPS: {frame_idx / elapsed:.1f}  |  Accident Detected: {accident_detected}")
    print(f"   Output saved → {output_path}")
    return accident_detected


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Accident Detection Inference")
    parser.add_argument("--video",     required=True,              help="Path to input video")
    parser.add_argument("--output",    default="output.mp4",       help="Path for annotated output video")
    parser.add_argument("--cnn",       default=DEFAULT_CNN_PATH,   help="Path to CNN feature extractor (.keras)")
    parser.add_argument("--gru",       default=DEFAULT_GRU_PATH,   help="Path to GRU model (.keras)")
    parser.add_argument("--threshold", default=ACCIDENT_THRESHOLD, type=float, help="Accident probability threshold")
    args = parser.parse_args()

    cnn_model, gru_model = load_models(args.cnn, args.gru)
    run_inference(args.video, args.output, cnn_model, gru_model, threshold=args.threshold)
