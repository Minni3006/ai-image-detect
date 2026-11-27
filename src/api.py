"""
api.py
Production-ready REST API for the AI-Generated Image Detector.
Built with Starlette & Uvicorn for asynchronous high-throughput inference.

Endpoints:
  GET  /              API overview and documentation
  GET  /health        Service health and runtime device info
  GET  /model-info    Model architecture specifications and parameter counts
  POST /predict       Fast classification (multipart/form-data image upload)
  POST /analyze       Comprehensive analysis: prediction + FFT + ELA + EXIF forensics

Run with:
  python src/api.py
  or
  uvicorn src.api:app --host 0.0.0.0 --port 8000
"""

import io
import time
from typing import Dict

import uvicorn
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from src.config import CFG
from src.forensics import compute_ela, compute_fft_spectrum, compute_noise_residual, extract_metadata_forensics
from src.inference import InvalidImageError, LoadedModel, check_image_bytes, describe_device, load_detector, model_statistics, predict

_DETECTOR: LoadedModel = None


def get_detector() -> LoadedModel:
    global _DETECTOR
    if _DETECTOR is None:
        _DETECTOR = load_detector()
    return _DETECTOR


async def root_endpoint(request: Request) -> JSONResponse:
    return JSONResponse({
        "service": "AI-Generated Image Detector API",
        "version": "2.0.0",
        "model": "ResNet-18 (Transfer Learning on CIFAKE)",
        "endpoints": {
            "GET /health": "System status and hardware acceleration info",
            "GET /model-info": "Model architecture and parameter breakdown",
            "POST /predict": "Upload image (multipart 'file') for REAL vs AI-GENERATED prediction",
            "POST /analyze": "Upload image for full forensic suite (prediction + FFT + ELA + Metadata)",
        },
        "documentation": "https://github.com/your-org/ai-generated-image-detector",
    })


async def health_endpoint(request: Request) -> JSONResponse:
    try:
        det = get_detector()
        dev = describe_device(det.device)
        return JSONResponse({
            "status": "healthy",
            "model_ready": True,
            "device": dev,
            "notices": det.notices,
        })
    except Exception as exc:
        return JSONResponse({"status": "degraded", "model_ready": False, "error": str(exc)}, status_code=500)


async def model_info_endpoint(request: Request) -> JSONResponse:
    det = get_detector()
    stats = model_statistics(det)
    dev = describe_device(det.device)
    return JSONResponse({
        "architecture": "ResNet-18",
        "approach": "Transfer Learning with ImageNet pretrained backbone",
        "dataset": "CIFAKE",
        "classes": ["REAL", "AI-GENERATED"],
        "parameters": {
            "total": stats["total_params"],
            "trainable": stats["trainable_params"],
            "frozen": stats["frozen_params"],
        },
        "training_state": {
            "checkpoint_epoch": stats["checkpoint_epoch"],
            "val_f1": stats["val_f1"],
            "selection_metric": stats["selection_metric"],
            "seed": stats["seed"],
        },
        "device": dev,
        "input_resolution": f"{CFG['image']['crop_size']}x{CFG['image']['crop_size']}x3",
    })


async def predict_endpoint(request: Request) -> JSONResponse:
    t0 = time.perf_counter()
    form = await request.form()
    upload = form.get("file")

    if upload is None:
        return JSONResponse({"error": "Missing multipart form field 'file' containing the image."}, status_code=400)

    try:
        contents = await upload.read()
        filename = getattr(upload, "filename", "unnamed.jpg") or "unnamed.jpg"
        chk = check_image_bytes(contents, filename)
        det = get_detector()

        result = predict(det, chk.image)
        total_time_ms = round((time.perf_counter() - t0) * 1000, 2)

        return JSONResponse({
            "status": "success",
            "filename": filename,
            "prediction": result["predicted_class"],
            "confidence": result["confidence"],
            "probabilities": {
                "REAL": result["prob_real"],
                "AI-GENERATED": result["prob_ai_generated"],
            },
            "logits": result["logits"],
            "resolution": f"{chk.width}x{chk.height}",
            "file_size_kb": round(chk.file_size_kb, 1),
            "warnings": chk.warnings,
            "timings_ms": {
                **result["timings"],
                "total_api_ms": total_time_ms,
            },
        })
    except InvalidImageError as exc:
        return JSONResponse({"status": "error", "error": f"Invalid image: {exc}"}, status_code=422)
    except Exception as exc:
        return JSONResponse({"status": "error", "error": f"Inference failure: {exc}"}, status_code=500)


async def analyze_endpoint(request: Request) -> JSONResponse:
    t0 = time.perf_counter()
    form = await request.form()
    upload = form.get("file")

    if upload is None:
        return JSONResponse({"error": "Missing multipart form field 'file' containing the image."}, status_code=400)

    try:
        contents = await upload.read()
        filename = getattr(upload, "filename", "unnamed.jpg") or "unnamed.jpg"
        chk = check_image_bytes(contents, filename)
        det = get_detector()

        # Neural prediction
        result = predict(det, chk.image)

        # Multi-method forensics
        fft_res = compute_fft_spectrum(chk.image)
        ela_res = compute_ela(chk.image)
        noise_res = compute_noise_residual(chk.image)
        meta_res = extract_metadata_forensics(chk.image)

        total_time_ms = round((time.perf_counter() - t0) * 1000, 2)

        return JSONResponse({
            "status": "success",
            "filename": filename,
            "neural_prediction": {
                "class": result["predicted_class"],
                "confidence": result["confidence"],
                "probabilities": {
                    "REAL": result["prob_real"],
                    "AI-GENERATED": result["prob_ai_generated"],
                },
                "logits": result["logits"],
            },
            "forensics": {
                "spectral": {
                    "high_frequency_ratio": round(fft_res["high_freq_ratio"], 4),
                    "spectral_entropy": round(fft_res["spectral_entropy"], 4),
                    "summary": fft_res["summary"],
                },
                "compression_ela": {
                    "mean_error": round(ela_res["mean_error"], 2),
                    "max_error": round(ela_res["max_error"], 2),
                    "summary": ela_res["summary"],
                },
                "noise_uniformity": {
                    "uniformity_score": round(noise_res["uniformity_score"], 4),
                    "summary": noise_res["summary"],
                },
                "metadata": {
                    "authenticity_signal": meta_res["authenticity_signal"],
                    "ai_indicators": meta_res["ai_indicators"],
                    "camera_hardware": meta_res["has_camera_hardware"],
                    "findings": meta_res["findings"],
                },
            },
            "resolution": f"{chk.width}x{chk.height}",
            "total_ms": total_time_ms,
        })
    except InvalidImageError as exc:
        return JSONResponse({"status": "error", "error": f"Invalid image: {exc}"}, status_code=422)
    except Exception as exc:
        return JSONResponse({"status": "error", "error": f"Analysis failure: {exc}"}, status_code=500)


routes = [
    Route("/", root_endpoint, methods=["GET"]),
    Route("/health", health_endpoint, methods=["GET"]),
    Route("/model-info", model_info_endpoint, methods=["GET"]),
    Route("/predict", predict_endpoint, methods=["POST"]),
    Route("/analyze", analyze_endpoint, methods=["POST"]),
]

middleware = [
    Middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]),
]

app = Starlette(debug=False, routes=routes, middleware=middleware)

if __name__ == "__main__":
    print("Starting AI Image Detector API on http://127.0.0.1:8000 ...")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
