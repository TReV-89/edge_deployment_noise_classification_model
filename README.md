# Edge Deployment Noise Classification Model (SunEcho / SEAS-2)

Raspberry Pi edge-inference script for environmental noise classification using a **TensorFlow Lite** model (`.tflite`).  
The script records short audio clips, runs on-device inference, and uploads both the audio and inference metadata to remote API endpoints.

## What’s in this repo

- `sunecho_pi_updated_script.py`  
  Main Raspberry Pi inference + upload loop for device **SEAS-2**.
- (Expected on device) a `.tflite` model file referenced by the script:
  `/home/pi/environmentsensor/quantizedmodels/SunEchov19_specs_float32.tflite`

## High-level flow

Each cycle:

1. **Measure ambient audio level** using `soundmeter` to compute a dynamic threshold (RMS + dBFS conversion).
2. **Record audio** via `arecord` (default 5 seconds at 44.1kHz, stereo).
3. **Resample to 16kHz**, convert to mono float32.
4. **Run TFLite inference** using `tflite_runtime.interpreter.Interpreter`.
5. **Upload the recorded `.wav`** to the audio endpoint.
6. **Upload inference metadata** (predicted label + probability) to the inference endpoint.
7. **Delete the local `.wav`** and sleep until the next loop.

## Model / Labels

The script performs 19-class classification with a fixed label order:

- animal
- bar-restaurant-nightclub
- boda-boda-motorcycle
- car-alarm
- car-or-truck
- community-radio
- construction-site
- crowd-noise
- fabrication-workshop
- generator
- hawker-vendor
- herbalists
- mobile-music
- motorvehicle-horn
- motorvehicle-siren
- other
- religious-venue
- school
- street-preacher

Label decoding is done by index (`argmax`) using `index_to_label`.

## Requirements

### Hardware / OS
- Raspberry Pi (or Linux SBC)
- Working microphone input (the script assumes an ALSA capture device)
- `arecord` available (ALSA utils)

### Python dependencies
Install (preferably in a venv):

- `numpy`
- `requests`
- `soundfile`
- `scipy`
- `scikit-learn`
- `tflite-runtime`

Example:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy requests soundfile scipy scikit-learn tflite-runtime
```

### System dependencies
- `libsndfile` (needed by `soundfile`)
- `alsa-utils` (provides `arecord`)
- `soundmeter` binary installed at: `/home/pi/.local/bin/soundmeter` (as referenced in the script)

## Configuration (important)

These values are currently hard-coded inside `sunecho_pi_updated_script.py`:

### Model + counter paths
- `MODEL_PATH = "/home/pi/environmentsensor/quantizedmodels/SunEchov19_specs_float32.tflite"`
- `COUNTER_FILE = "/home/pi/environmentsensor/scripts/counter.txt"`

### Audio capture parameters
- `RECORD_SECONDS = 5`
- `SAMPLE_RATE = 44100`
- `TARGET_SR = 16000`
- `ARECORD_DEV = "plug:dmic_sv"`

### Loop timing
- `LOOP_INTERVAL = 10 * 60` (10 minutes)

### Upload endpoints + device id
- `AUDIO_ENDPOINT     = "https://noise-sensors-dashboard.herokuapp.com/audio/"`
- `INFERENCE_ENDPOINT = "https://noise-sensors-dashboard.herokuapp.com/device_metrics/sound-inference-data/"`
- `DEVICE_ID          = "SEAS-2"`

If you are deploying to a different device or server, update these before running.

## Running

From the Pi:

```bash
python3 sunecho_pi_updated_script.py
```

The script runs indefinitely until interrupted:

- `Ctrl+C` to stop

## Output / Logging

The script prints informational messages and also prints debug response info from the server, including HTTP status codes and response bodies for both uploads.

## Notes / Troubleshooting

- **`soundmeter` parsing**: the script expects output containing `avg: <number>`. If your `soundmeter` output format differs, adjust the regex in `get_avg_rms()`.
- **Audio device**: if recording fails, list capture devices and adjust `ARECORD_DEV`:
  ```bash
  arecord -L
  arecord -l
  ```
- **TFLite runtime**: ensure the installed `tflite-runtime` matches your Pi architecture and Python version.

## Security / Privacy

This script uploads recorded audio to a remote endpoint. Make sure this aligns with your deployment’s privacy requirements and consent/notification policies.

## License

Add your preferred license (MIT/Apache-2.0/etc.) if you plan to distribute this repository.
