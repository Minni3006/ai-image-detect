# A Deep Learning & Multi-Method Forensic Framework for Detecting AI-Generated Images

A professional ResNet-18 transfer-learning framework that detects whether an image is **REAL** or
**AI-GENERATED**, combined with an enterprise multi-modal forensic inspection suite, Streamlit dashboard,
batch screening engine, robustness perturbation lab, and high-performance REST API.

> **Evaluation scope:** all reported model accuracy metrics come from the **held-out CIFAKE test set**
> (20,000 images). Real-world generalization is supported and cross-checked via multi-method signal forensics (2D FFT, ELA, and PRNU noise residual).

---

## 1. Project Overview & New Capabilities

| Component | Description |
|---|---|
| **Core Architecture** | ResNet-18, pretrained on ImageNet (`IMAGENET1K_V1`), transfer learning with `Linear(512 → 2)` |
| **Classification Task** | Binary classification — `0 = REAL`, `1 = AI-GENERATED` |
| **Training Dataset** | CIFAKE (Bird & Lotfi, 2023) — balanced 50/50 Real vs Diffusion thumbnails |
| **Dual Grad-CAM** | Computes live gradient-weighted activation maps for both predicted and alternate classes |
| **2D FFT Spectrum** | 2D Fourier Transform magnitude spectrum detecting GAN/diffusion upsampler checkerboard artifacts |
| **Error Level Analysis (ELA)** | Differential JPEG compression map highlighting manipulated regions or synthetic edges |
| **Sensor Noise (PRNU)** | High-frequency residual extraction measuring cross-quadrant noise uniformity |
| **Batch Screening** | High-throughput multi-image screening with progress tracking, CSV/JSON report exports |
| **Side-by-Side Comparison** | Direct forensic comparison between Specimen A and Specimen B (Δ AI probabilities & spectra) |
| **Robustness Stress Lab** | Adversarial and transmission perturbation testing (JPEG 95→20, blur, noise, contrast) |
| **Audit Report Export** | Generates standalone, publication-grade HTML audit documents formatted for PDF printing |
| **REST API Service** | Production asynchronous ASGI service (`src/api.py`) with `/predict`, `/analyze`, and `/health` |
| **Hardware** | NVIDIA GeForce GTX 1650 (4 GB VRAM) with automatic CPU fallback |

---

## 2. Multi-Modal Forensic Analysis Suite

Physical camera sensors and generative AI models leave fundamentally distinct physical and mathematical footprints. This framework combines deep learning with classical digital signal forensics:

```
Specimen Image
      │
      ├──► Preprocessing (256 px resize → 224 center-crop → ImageNet norm)
      │         └──► ResNet-18 Backbone ──► 512-d Latent Vector ──► Softmax [REAL, AI-GEN]
      │                   └──► Layer4 Backpropagation ──► Dual Grad-CAM Heatmaps
      │
      ├──► 2D Discrete Fourier Transform (FFT) ──► Log Magnitude Spectrum & High-Freq Energy Ratio
      ├──► Error Level Analysis (ELA) ──► 90% JPEG Delta Map & Mean Error Discrepancy
      ├──► High-Pass Median Filtering ──► Noise Residual Layer & Cross-Quadrant Uniformity Ratio
      └──► Metadata & Header Audit ──► EXIF Camera Tags, Automatic1111/Midjourney/C2PA Detection
```

1. **Dual-Class Grad-CAM Explainability**:
   - Computes model gradients with respect to `layer4` feature activations.
   - Allows toggling between the predicted class and the alternate class to see why the model leaned one way over the other.
2. **2D Fast Fourier Transform (FFT)**:
   - Generates the 2D log magnitude frequency spectrum.
   - Detects periodic frequency spikes and high-frequency energy anomalies typical of generative deconvolution grid artifacts.
3. **Error Level Analysis (ELA)**:
   - Re-compresses the specimen at a calibrated 90% JPEG quality in memory.
   - Highlights discrepancies in compression error levels across surfaces, revealing synthetic textures or spliced elements.
4. **Photo Response Non-Uniformity (PRNU) & Sensor Noise**:
   - Isolates the high-frequency sensor noise layer using 3×3 median filter subtraction.
   - Evaluates cross-quadrant noise variance uniformity (cameras have uniform sensor noise; AI images often have stark disparities).
5. **Metadata & Provenance Inspector**:
   - Extracts camera hardware tags (Make, Model, Exposure, Lens) vs stripped metadata.
   - Scans file headers for explicit generative signatures (e.g. `Stable Diffusion`, `prompt:`, `sampler:`, `Midjourney`, `C2PA`).

---

## 3. Interactive Streamlit Dashboard

Launch the unified dashboard with:
```bash
streamlit run app.py
```

### Dashboard Pages

| Page | Features |
|---|---|
| **🏠 Dashboard** | Framework overview, quick launcher, key test metrics, dataset split statistics, pipeline flow |
| **🔍 Image Analysis** | Single image inspection, sample preset demos, prediction meter, dual Grad-CAM, 2D FFT, ELA, PRNU noise, EXIF audit, 4-Panel Evidence Sheet export, printable HTML report download |
| **📁 Batch Screening** | Multi-image screening engine, live throughput (FPS), summary statistics, verdict filtering, exportable CSV & JSON |
| **⚖️ Compare Images** | Side-by-side forensic contrast between Specimen A and Specimen B, delta probabilities, dual spectra, dual ELA |
| **🧪 Robustness Lab** | Stress testing against JPEG compression, Gaussian blur, Gaussian noise, and contrast; resilience score calculation |
| **📊 Model Performance** | Held-out CIFAKE test metrics (81.75% acc, 0.8218 F1), confusion matrix, ROC curve, per-class tables |
| **📜 Prediction History** | Local prediction audit log, searchable history table, CSV export, history toggle |
| **🧠 About the Model** | Live parameter counters (11.18M total, 1,026 trainable, 11.18M frozen), training state, preprocessing specs |
| **ℹ️ About Project** | Research motivation, dataset composition, error modes on external images, scientific guidelines |

---

## 4. REST API Service (`src/api.py`)

A high-performance asynchronous REST API powered by Starlette and Uvicorn.

### Starting the API:
```bash
python src/api.py
# or: uvicorn src.api:app --host 0.0.0.0 --port 8000
```

### Endpoints:
- `GET /` — API documentation and endpoint registry.
- `GET /health` — Health check, model status, and device acceleration info.
- `GET /model-info` — Architecture specifications, live parameter counts, and training state.
- `POST /predict` — Fast classification: upload multipart image `file` and receive predicted class, confidence, softmax probabilities, logits, and latency timings.
- `POST /analyze` — Full multi-modal forensic inspection: returns prediction + 2D FFT high-frequency ratio + ELA mean/max error + noise uniformity ratio + metadata findings.

#### Example API Request:
```bash
curl -X POST "http://localhost:8000/predict" \
     -F "file=@assets/samples/sample_authentic_nature.jpg"
```

---

## 5. Command-Line Interface (CLI)

The command-line tool `src/predict.py` supports single-image inference, batch processing, JSON output, and multi-method forensics:

```bash
# Single image prediction
python src/predict.py --image path\to\specimen.jpg

# Include multi-method forensics (FFT, ELA, metadata)
python src/predict.py --image path\to\specimen.jpg --forensics

# Output as structured JSON (for script pipelines)
python src/predict.py --image path\to\specimen.jpg --forensics --json

# High-throughput batch directory screening
python src/predict.py --batch path\to\image_folder --csv batch_results.csv
```

---

## 6. Installation & Environment Setup

```bash
cd ai_generated_image_detector

# Activate virtual environment
.venv\Scripts\activate

# Install requirements
pip install -r requirements.txt
```

### Running Tests
Execute the full automated pytest suite (37 test cases covering forensics, model inference, robustness, batch processing, evidence sheet rendering, and reporting):
```bash
python -m pytest
```

---

## 7. Model Performance on Held-Out CIFAKE Test Set

Source: `results/metrics/test_metrics.json` (checkpoint epoch 2, seed 42, 20,000 images).

| Metric | Value |
|---|---|
| **Accuracy** | **81.75 %** |
| **Precision (AI-GENERATED)** | 0.8030 |
| **Recall (AI-GENERATED)** | 0.8415 |
| **F1-Score (AI-GENERATED)** | **0.8218** |
| **ROC-AUC** | **0.8996** |

| | Predicted REAL | Predicted AI-GENERATED |
|---|---|---|
| **True REAL** | 7,936 | 2,064 |
| **True AI-GENERATED** | 1,585 | 8,415 |

---

## 8. Project Structure

```
ai_generated_image_detector/
├── app.py                     Streamlit dashboard (navigation, sidebar, routing)
├── config.yaml                Central configuration (seed, paths, preprocessing, training)
├── requirements.txt           Package dependencies
├── assets/
│   └── samples/               Sample specimens for quick demonstration
├── src/
│   ├── api.py                 REST API service (Starlette/Uvicorn: /predict, /analyze)
│   ├── batch_processor.py     High-throughput batch screening engine
│   ├── config.py              Global configuration, seeds, device management
│   ├── forensics.py           Multi-method forensics (2D FFT, ELA, PRNU noise, EXIF)
│   ├── history.py             Local prediction history logger (CSV)
│   ├── inference.py           Core inference service (validation, checkpoints, timings)
│   ├── model.py               ResNet-18 architecture definition and head replacement
│   ├── predict.py             CLI interface (single, batch, JSON, forensic flags)
│   ├── preprocessing.py       Dataset splitting and validation
│   ├── reports.py             Forensic audit report generator (standalone HTML/PDF)
│   ├── robustness.py          Adversarial & perturbation stress lab (JPEG, blur, noise)
│   ├── samples.py             Sample preset management
│   ├── visualization.py       Grad-CAM and 4-Panel Evidence Sheet generation
│   └── ui/                    User interface components, design tokens, and pages
├── models/
│   └── best_model.pth         Trained ResNet-18 checkpoint (44.8 MB)
├── results/
│   ├── figures/               Confusion matrix and ROC curve plots
│   ├── metrics/               test_metrics.json, classification report, dataset report
│   └── predictions/           prediction_history.csv
└── tests/                     Automated pytest test suite (37 tests)
```

---

## 9. Academic & Forensic Integrity

- Every prediction, probability, and Grad-CAM map is computed live from the trained PyTorch neural network.
- Frequency spectra and Error Level Analysis maps are computed deterministically via standard signal processing algorithms without simulation or artificial manipulation.
- Reports and predictions include explicit confidence estimates and scientific disclaimers regarding dataset boundaries.
