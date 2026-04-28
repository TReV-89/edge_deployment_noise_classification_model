#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SunEcho Pi Inference Script — SEAS-2
Doc 1 logic preserved; only change is tf.lite.Interpreter → tflite_runtime.Interpreter
"""

import subprocess
import requests
import datetime
import os
import math
import re
import sys
import time

import numpy as np
from sklearn.preprocessing import OneHotEncoder
import soundfile as sf
from scipy.signal import resample_poly
from math import log10
from tflite_runtime.interpreter import Interpreter  # ← swapped from tf.lite.Interpreter

# ─── Endpoints & Device ──────────────────────────────────────────────────────

AUDIO_ENDPOINT     = "https://noise-sensors-dashboard.herokuapp.com/audio/"
INFERENCE_ENDPOINT = "https://noise-sensors-dashboard.herokuapp.com/device_metrics/sound-inference-data/"
DEVICE_ID          = "SEAS-2"

# ─── 19-Class Label Map (OHE-ordered, exactly as in doc 1) ───────────────────

classes = {
    'animal':                   [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    'bar-restaurant-nightclub': [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    'boda-boda-motorcycle':     [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    'car-alarm':                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    'car-or-truck':             [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    'community-radio':          [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    'construction-site':        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    'crowd-noise':              [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    'fabrication-workshop':     [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    'generator':                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    'hawker-vendor':            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    'herbalists':               [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    'mobile-music':             [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    'motorvehicle-horn':        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    'motorvehicle-siren':       [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    'other':                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    'religious-venue':          [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    'school':                   [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    'street-preacher':          [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
}

class_names    = list(classes.keys())
labels_encoded = np.array(list(classes.values()))

# Build and fit OHE exactly as doc 1 did — used for inverse_transform label decoding
ohe = OneHotEncoder(sparse_output=False)
ohe.fit(np.array(class_names).reshape(-1, 1))

# index → label lookup (same derivation as doc 1)
index_to_label = {i: label for i, label in enumerate(class_names)}

# ─── Config ───────────────────────────────────────────────────────────────────

MODEL_PATH      = "/home/pi/environmentsensor/quantizedmodels/SunEchov19_specs_float32.tflite"
COUNTER_FILE    = "/home/pi/environmentsensor/scripts/counter.txt"

RECORD_SECONDS  = 5
SAMPLE_RATE     = 44100
TARGET_SR       = 16000

ARECORD_DEV     = "plug:dmic_sv"
SOUND_METER_DUR = 5
LOOP_INTERVAL   = 10 * 60  # seconds

# ─── SoundMeter Helpers ───────────────────────────────────────────────────────

def get_avg_rms(duration):
    try:
        proc = subprocess.run(
            ["/home/pi/.local/bin/soundmeter", "--collect", "--seconds", str(duration)],
            check=True,
            capture_output=True,
            text=True
        )
    except subprocess.CalledProcessError as e:
        print("✗ soundmeter failed:", e, file=sys.stderr)
        sys.exit(1)

    m = re.search(r'avg:\s*(\d+)', proc.stdout)
    if not m:
        print("⚠️ Could not parse avg from soundmeter output:\n", proc.stdout, file=sys.stderr)
        sys.exit(1)
    return int(m.group(1))


def rms_to_dbfs(rms):
    if rms <= 0:
        return float("-inf")
    return 20 * log10(rms / 32767)

# ─── Audio + Inference Helpers ────────────────────────────────────────────────

def load_audio(path, target_sr=TARGET_SR):
    waveform, sr = sf.read(path)
    if sr != target_sr:
        g = math.gcd(sr, target_sr)
        waveform = resample_poly(waveform, target_sr // g, sr // g, axis=0)
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    return waveform.astype(np.float32)


def run_inference(model_path, audio_path):
    x = load_audio(audio_path)

    # ← Only change from doc 1: Interpreter sourced from tflite_runtime, not tf.lite
    interpreter = Interpreter(model_path=model_path)
    inp = interpreter.get_input_details()[0]
    interpreter.resize_tensor_input(inp['index'], x.shape)
    interpreter.allocate_tensors()
    interpreter.set_tensor(inp['index'], x)
    interpreter.invoke()

    out = interpreter.get_output_details()[0]
    raw = interpreter.get_tensor(out['index'])
    scale, zp = out['quantization']
    if scale > 0:
        logits = (raw.astype(np.float32) - zp) * scale
    else:
        logits = raw.astype(np.float32)

    exps  = np.exp(logits - np.max(logits, keepdims=True))
    probs = exps / np.sum(exps, keepdims=True)

    idx   = int(np.argmax(probs, axis=-1))
    label = index_to_label[idx]
    prob  = float(probs[0][idx] if probs.ndim > 1 else probs[idx])
    return label, prob

# ─── Counter ──────────────────────────────────────────────────────────────────

def get_and_update_counter():
    today = datetime.datetime.now().strftime("%Y-%m-%d")
    cnt = 1

    if os.path.exists(COUNTER_FILE):
        try:
            with open(COUNTER_FILE, "r") as f:
                content = f.read().strip()
            prev_date, prev_cnt = content.split(",", 1)
            if prev_date == today:
                cnt = int(prev_cnt) + 1
            else:
                cnt = 1
        except Exception:
            cnt = 1

    with open(COUNTER_FILE, "w") as f:
        f.write(f"{today},{cnt}")

    return cnt, today

# ─── Main Cycle ───────────────────────────────────────────────────────────────

def main():
    # 0) Dynamic threshold
    print(f"[INFO] Sampling {SOUND_METER_DUR}s for threshold…")
    threshold = get_avg_rms(SOUND_METER_DUR)
    dbfs      = rms_to_dbfs(threshold)
    print(f"[INFO] → avg RMS = {threshold}, ~{dbfs:.1f} dBFS")

    # Give ALSA a moment to free the HAT
    time.sleep(5)

    # 1) Filename
    count, date = get_and_update_counter()
    fname = f"{count}.wav"

    # 2) Record
    try:
        subprocess.run(
            ["arecord", "-D", ARECORD_DEV,
             "-c2", "-r", str(SAMPLE_RATE),
             "-f", "S32_LE", "-t", "wav",
             "-d", str(RECORD_SECONDS),
             "-V", "mono", "-v", fname],
            check=True
        )
        print(f"[INFO] Recorded {fname}")
    except subprocess.CalledProcessError as e:  # ← fixed typo (CalledPulmonaryError) from doc 1
        print("ERROR: Recording failed:", e)
        return

    # 3) Inference
    label, prob = run_inference(MODEL_PATH, fname)
    print(f"[INFO] Inferred class: {label} Probability: ({prob:.4f})")

    # 4) Upload audio (dBFS as triggering_threshold, cast to int)
    time_rec = datetime.datetime.utcnow().replace(microsecond=0).isoformat() + "Z"
    try:
        threshold_value = int(round(abs(dbfs), 0))
        with open(fname, "rb") as f:
            files = {"audio": (fname, f, "audio/wav")}
            data  = {
                "time_recorded":        time_rec,
                "device":               DEVICE_ID,
                "triggering_threshold": threshold_value
            }
            resp = requests.post(
                AUDIO_ENDPOINT,
                data=data,
                files=files,
                timeout=15
            )
        print(f"[DEBUG] Audio upload code: {resp.status_code}")
        print(f"[DEBUG] Audio server body: {resp.text}")
        resp.raise_for_status()
        print("[INFO] Audio uploaded")
    except Exception as e:
        print("ERROR uploading audio:", e)

    # 5) Upload inference result
    try:
        payload = {
            "device":                DEVICE_ID,
            "inference_probability": prob,
            "inference_class":       label,
            "inferred_audio_name":   fname
        }
        resp2 = requests.post(INFERENCE_ENDPOINT, json=payload, timeout=10)
        print(f"[DEBUG] Inference upload code: {resp2.status_code}")
        print(f"[DEBUG] Inference server body: {resp2.text}")
        resp2.raise_for_status()
        print("[INFO] Inference data uploaded")
    except Exception as e:
        print("ERROR uploading inference:", e)

    # 6) Cleanup
    try:
        os.remove(fname)
        print(f"[INFO] Removed {fname}")
    except OSError as e:
        print("WARNING: Could not remove file:", e)


# ─── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    try:
        while True:
            main()
            time.sleep(LOOP_INTERVAL)
    except KeyboardInterrupt:
        print("\nExiting on user request.")
