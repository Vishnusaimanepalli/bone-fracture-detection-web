# FractureAI — Bone Fracture Detection Web Application

FractureAI is a Flask and PyTorch web application for binary bone X-ray classification (`fractured` vs. `not_fractured`) using VGG19 transfer learning.

> **Research & Educational Disclaimer:** This AI result is for research and educational assistance and is not a medical diagnosis. It does not replace evaluation by a qualified radiologist or physician.

---

## Project Structure

```text
FractureAI/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── models/
│   └── README.md
├── backend/
│   ├── __init__.py
│   ├── model_loader.py
│   ├── preprocessing.py
│   ├── inference.py
│   └── validation.py
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── analyze.html
│   ├── model_info.html
│   ├── history.html
│   └── about.html
├── static/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   ├── main.js
│   │   ├── analyze.js
│   │   └── history.js
│   └── images/
│       └── xray-visual.svg
└── tests/
    ├── test_model_loading.py
    ├── test_preprocessing.py
    └── test_inference.py
```

---

## 1. Python Environment Setup

Python 3.10+ (tested on Python 3.12.7) is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

## 2. Dependency Installation

```powershell
pip install -r requirements.txt
```

## 3. Model Checkpoint Placement

Because large `.pth` files are added manually after setup:

1. Copy your trained PyTorch VGG19 checkpoint into the `models/` directory and rename it to:
   ```text
   models/fracture_model.pth
   ```
2. Optionally override the checkpoint path with an environment variable:
   ```powershell
   $env:FRACTURE_MODEL_PATH = "C:\path\to\your_checkpoint.pth"
   ```
3. Restart the Flask application after adding or changing the checkpoint.

### Supported Checkpoint Formats & Optional Environment Overrides

`backend/model_loader.py` inspects the checkpoint once at startup (without substituting generic ImageNet weights or mock predictions) and supports:
- Raw `state_dict` (`vgg19` or `vgg19_bn`, including modified `classifier` heads with 1-logit sigmoid or 2-logit softmax outputs)
- Checkpoint dictionaries (`model_state_dict`, `state_dict`, `model`, `net`, or `weights`)
- Full serialized `torch.nn.Module` checkpoints

If your training notebook used non-default preprocessing or class ordering and did not embed that metadata in the checkpoint dictionary, configure it via environment variables before starting Flask:

| Variable | Default | Description |
|---|---|---|
| `FRACTURE_MODEL_PATH` | `models/fracture_model.pth` | Path to trained `.pth` checkpoint |
| `FRACTURE_MODEL_URL` | Unset | Optional direct HTTPS download URL if checkpoint is missing or an unresolved Git LFS pointer |
| `FRACTURE_DEVICE` | Auto (`cuda` if available else `cpu`) | Force `cpu` or `cuda` |
| `TORCH_NUM_THREADS` | `2` | CPU thread count for PyTorch inference |
| `FRACTURE_INFERENCE_CHUNK_SIZE` | `4` | Max images per forward pass inside `/api/predict/batch` |
| `FRACTURE_XRAY_CONTENT_CHECK` | `true` | Enable non-X-ray image content heuristic screening |
| `FRACTURE_INPUT_SIZE` | `224,224` | Input height,width |
| `FRACTURE_RESIZE_STRATEGY` | `resize` | `resize` or `center_crop` |
| `FRACTURE_RESIZE_SHORTER_SIDE` | `256` | Used when `center_crop` is active |
| `FRACTURE_NORM_MEAN` | `0.485,0.456,0.406` | Channel normalization means |
| `FRACTURE_NORM_STD` | `0.229,0.224,0.225` | Channel normalization stds |
| `FRACTURE_CLASS_NAMES` | `fractured,not_fractured` | Index `0,1` class mapping |
| `FRACTURE_SIGMOID_POSITIVE_CLASS` | `not_fractured` | Positive class when output has 1 logit |
| `FRACTURE_MAX_FILE_SIZE_MB` | `16` | Maximum per-file upload size (MB) |
| `FRACTURE_MAX_BATCH_FILES` | `200` | Maximum files per batch upload |

## 4. Running Locally

```powershell
python app.py
```

Then open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

### Available Pages & API Endpoints

- **Pages:** `/`, `/analyze`, `/model-information`, `/history`, `/about`
- **API:**
  - `GET /api/health` — Returns application health, model load state, device, and preprocessing configuration.
  - `POST /api/predict` — Single image prediction (`multipart/form-data` field `image`). Returns HTTP `503` if the checkpoint is missing.
  - `POST /api/predict/batch` — Multi-image prediction (`multipart/form-data` field `images`). Returns individual per-file results so invalid files do not fail the batch.

## 5. Deploying to Render

This repository includes `Procfile`, `render.yaml`, `.python-version`, and `.gitattributes` (Git LFS for `models/fracture_model.pth`).

- **Runtime:** Python `3.12.7`
- **Build Command:**
  ```bash
  pip install --upgrade pip && pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt
  ```
- **Start Command:**
  ```bash
  gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 2 --timeout 180
  ```
- **Health Check Path:** `/api/health`
- **Recommended Environment Variables:**
  - `PYTHON_VERSION=3.12.7`
  - `FRACTURE_DEVICE=cpu`
  - `TORCH_NUM_THREADS=2`
  - `FRACTURE_INFERENCE_CHUNK_SIZE=4`
  - `FRACTURE_MODEL_URL` *(optional fallback if deploying without Git LFS checkout)*
- **Instance Memory Note:** `models/fracture_model.pth` is `532.46 MB`, and VGG19 + PyTorch requires ~750 MB–1 GB RAM during inference. Use a Render plan with at least **1–2 GB RAM** (e.g., `Standard`), as the 512 MB Free tier can exceed memory limits.

## 6. Running Automated Tests

```powershell
python -m unittest discover -s tests -v
```

## 7. Troubleshooting

- **`Checkpoint Missing` / HTTP `503 MODEL_NOT_LOADED`:** Verify `models/fracture_model.pth` exists (or `FRACTURE_MODEL_PATH` / `FRACTURE_MODEL_URL` is set) and restart the app.
- **Unresolved Git LFS pointer on Render:** Ensure Git LFS is pulled on deploy or set `FRACTURE_MODEL_URL` to a direct download link for `fracture_model.pth`.
- **`Checkpoint inspection failed` (`incompatible_checkpoint`):** Ensure the file is a valid PyTorch VGG19/VGG19_BN checkpoint with a binary classification head (`1` or `2` output logits) and matching layer keys.
- **Predictions look inverted (`fractured` vs `not_fractured`):** Check your training `class_to_idx` ordering and set `FRACTURE_CLASS_NAMES=not_fractured,fractured` (or `FRACTURE_SIGMOID_POSITIVE_CLASS=fractured` for 1-logit models) if needed.

## 8. Model Limitations

- **X-ray content screening:** Format and content heuristics screen out chromatic photos, documents, certificates, screenshots, and blank images separately from VGG19, but without a dedicated X-ray-vs-non-X-ray neural model, arbitrary grayscale photographs cannot be guaranteed rejected.
- **Confidence is not medical certainty:** Softmax/sigmoid probabilities express relative model logit confidence and must not be interpreted as clinical certainty.
- **No fabricated benchmarks:** Accuracy, sensitivity, and specificity metrics are intentionally omitted until evaluated on your verified test split.
