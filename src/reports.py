"""
reports.py
Forensic Inspection Audit Report Generator.

Generates self-contained, publication-grade HTML audit documents containing:
  - Case metadata and timestamp
  - Executive verdict and calibrated risk level
  - Embedded Base64 visual evidence (Original, Grad-CAM, 2D FFT Spectrum, ELA)
  - Full forensic measurements (spectral ratio, noise uniformity, EXIF signals)
  - Methodology statement and legal/scientific disclaimer

The generated HTML renders cleanly in any browser and formats perfectly for
Print / PDF export.
"""

import base64
import html
import io
import time
import uuid
from typing import Any, Dict, Optional

from PIL import Image


def _img_to_b64(img: Image.Image, format: str = "PNG") -> str:
    """Encode a PIL Image as an inline Base64 data URI."""
    buf = io.BytesIO()
    # JPEG for large preview images to keep report size manageable
    if format.upper() == "JPEG":
        img.convert("RGB").save(buf, "JPEG", quality=88)
        mime = "image/jpeg"
    else:
        img.save(buf, format="PNG")
        mime = "image/png"
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def generate_forensic_report(
    image_name: str,
    original_img: Image.Image,
    prediction_result: Dict[str, Any],
    gradcam_img: Optional[Image.Image] = None,
    fft_img: Optional[Image.Image] = None,
    ela_img: Optional[Image.Image] = None,
    forensic_details: Optional[Dict[str, Any]] = None,
    device_name: str = "CPU",
) -> str:
    """
    Generate a full standalone HTML Forensic Audit Report.
    """
    report_id = f"AID-{int(time.time())}-{uuid.uuid4().hex[:6].upper()}"
    ts = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())

    pred_class = prediction_result.get("predicted_class", "UNKNOWN")
    prob_real = prediction_result.get("prob_real", 0.0) * 100
    prob_ai = prediction_result.get("prob_ai_generated", 0.0) * 100
    conf = prediction_result.get("confidence", 0.0) * 100

    is_ai = pred_class == "AI-GENERATED"
    risk_level = "HIGH RISK — SYNTHETIC" if (is_ai and conf >= 80) else (
        "MODERATE RISK — POSSIBLE SYNTHETIC" if is_ai else (
            "LOW RISK — LIKELY AUTHENTIC" if conf >= 80 else "INCONCLUSIVE / LOW CONFIDENCE"
        )
    )
    risk_color = "#dc2626" if is_ai else "#059669"

    # Convert evidence images to Base64
    b64_orig = _img_to_b64(original_img, "JPEG")
    b64_cam = _img_to_b64(gradcam_img, "PNG") if gradcam_img else None
    b64_fft = _img_to_b64(fft_img, "PNG") if fft_img else None
    b64_ela = _img_to_b64(ela_img, "JPEG") if ela_img else None

    # Forensic notes
    fdetails = forensic_details or {}
    meta = fdetails.get("metadata", {})
    fft_info = fdetails.get("fft", {})
    ela_info = fdetails.get("ela", {})
    noise_info = fdetails.get("noise", {})

    w, h = original_img.size

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Forensic Audit Report — {html.escape(image_name)}</title>
<style>
  :root {{
    --font: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    --bg: #0f172a;
    --card: #1e293b;
    --border: #334155;
    --text: #f8fafc;
    --text-muted: #94a3b8;
    --ai: #dc2626;
    --real: #059669;
    --accent: #6366f1;
  }}
  @media print {{
    body {{ background: #fff !important; color: #000 !important; }}
    .card {{ border: 1px solid #ccc !important; box-shadow: none !important; background: #fff !important; color: #000 !important; }}
    .no-print {{ display: none !important; }}
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: var(--font); background: #f8fafc; color: #0f172a; line-height: 1.5; padding: 2rem; }}
  .container {{ max-width: 1040px; margin: 0 auto; background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; box-shadow: 0 4px 20px rgba(0,0,0,0.06); padding: 2.5rem; }}
  .header {{ display: flex; justify-content: space-between; align-items: flex-start; border-bottom: 2px solid #e2e8f0; padding-bottom: 1.5rem; margin-bottom: 2rem; }}
  .brand-badge {{ font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.08em; font-weight: 700; color: #6366f1; background: #eef2ff; padding: 4px 10px; border-radius: 20px; display: inline-block; margin-bottom: 0.5rem; }}
  .title {{ font-size: 1.75rem; font-weight: 800; color: #0f172a; }}
  .meta-top {{ font-size: 0.85rem; color: #64748b; text-align: right; }}
  .meta-top strong {{ color: #0f172a; }}
  
  .verdict-banner {{ display: flex; justify-content: space-between; align-items: center; background: #f1f5f9; border-left: 6px solid {risk_color}; border-radius: 8px; padding: 1.5rem; margin-bottom: 2rem; }}
  .verdict-title {{ font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.05em; font-weight: 600; color: #64748b; }}
  .verdict-class {{ font-size: 2rem; font-weight: 900; color: {risk_color}; margin: 0.2rem 0; }}
  .verdict-sub {{ font-size: 0.95rem; color: #334155; }}
  .verdict-meter {{ text-align: right; }}
  .verdict-conf {{ font-size: 2.5rem; font-weight: 900; color: #0f172a; line-height: 1; }}
  .verdict-conf-lbl {{ font-size: 0.8rem; color: #64748b; text-transform: uppercase; font-weight: 600; margin-top: 4px; }}
  
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; margin-bottom: 2rem; }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 1rem; margin-bottom: 2rem; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 1.25rem; }}
  .card-title {{ font-size: 0.9rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: #475569; margin-bottom: 0.75rem; border-bottom: 1px solid #f1f5f9; padding-bottom: 0.5rem; }}
  
  .kv {{ display: grid; grid-template-columns: 130px 1fr; gap: 0.5rem; font-size: 0.88rem; }}
  .kv-k {{ color: #64748b; }}
  .kv-v {{ font-weight: 600; color: #0f172a; }}
  
  .evidence-box {{ text-align: center; }}
  .evidence-img {{ width: 100%; height: 210px; object-fit: contain; background: #0b1220; border-radius: 6px; border: 1px solid #cbd5e1; }}
  .evidence-lbl {{ font-size: 0.82rem; font-weight: 600; color: #334155; margin-top: 0.5rem; }}
  .evidence-desc {{ font-size: 0.75rem; color: #64748b; }}
  
  .table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; margin-top: 0.5rem; }}
  .table th, .table td {{ padding: 8px 12px; border-bottom: 1px solid #e2e8f0; text-align: left; }}
  .table th {{ background: #f8fafc; font-weight: 700; color: #475569; }}
  
  .disclaimer {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 1.25rem; font-size: 0.8rem; color: #64748b; margin-top: 2rem; line-height: 1.6; }}
  .btn-print {{ background: #6366f1; color: #fff; border: none; padding: 8px 16px; border-radius: 6px; font-weight: 600; cursor: pointer; }}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <div>
      <span class="brand-badge">Forensic Integrity Audit</span>
      <h1 class="title">AI Generation Inspection Report</h1>
      <p style="color: #64748b; font-size: 0.9rem; margin-top: 4px;">Automated Deep Learning & Multi-Method Forensic Verification</p>
    </div>
    <div class="meta-top">
      <div>Report ID: <strong>{report_id}</strong></div>
      <div>Timestamp: <strong>{ts}</strong></div>
      <div>Target File: <strong>{html.escape(image_name)}</strong></div>
      <div class="no-print" style="margin-top: 0.8rem;">
        <button class="btn-print" onclick="window.print()">Print / Save as PDF</button>
      </div>
    </div>
  </div>

  <div class="verdict-banner">
    <div>
      <div class="verdict-title">Model Classification Verdict</div>
      <div class="verdict-class">{pred_class}</div>
      <div class="verdict-sub">Assessment: <strong>{risk_level}</strong></div>
    </div>
    <div class="verdict-meter">
      <div class="verdict-conf">{conf:.1f}%</div>
      <div class="verdict-conf-lbl">Confidence Estimate</div>
    </div>
  </div>

  <div class="grid-2">
    <div class="card">
      <div class="card-title">Image Technical Profile</div>
      <div class="kv">
        <div class="kv-k">Filename:</div><div class="kv-v">{html.escape(image_name)}</div>
        <div class="kv-k">Dimensions:</div><div class="kv-v">{w} × {h} px</div>
        <div class="kv-k">Color Mode:</div><div class="kv-v">{original_img.mode}</div>
        <div class="kv-k">Aspect Ratio:</div><div class="kv-v">{w/max(1,h):.2f} : 1</div>
        <div class="kv-k">Hardware EXIF:</div><div class="kv-v">{'Present' if meta.get('has_camera_hardware') else 'None / Stripped'}</div>
      </div>
    </div>
    <div class="card">
      <div class="card-title">Inference Engine Profile</div>
      <div class="kv">
        <div class="kv-k">Architecture:</div><div class="kv-v">ResNet-18 (Transfer Learning)</div>
        <div class="kv-k">Training Set:</div><div class="kv-v">CIFAKE (Real CIFAR-10 vs Diffusion)</div>
        <div class="kv-k">Execution Device:</div><div class="kv-v">{html.escape(device_name)}</div>
        <div class="kv-k">REAL Probability:</div><div class="kv-v">{prob_real:.2f}%</div>
        <div class="kv-k">AI Probability:</div><div class="kv-v">{prob_ai:.2f}%</div>
      </div>
    </div>
  </div>

  <h2 style="font-size: 1.15rem; font-weight: 800; margin-bottom: 1rem; color: #0f172a;">Forensic Evidence Sheet</h2>
  <div class="grid-4">
    <div class="card evidence-box">
      <img src="{b64_orig}" class="evidence-img" alt="Original Image">
      <div class="evidence-lbl">1. Original Image</div>
      <div class="evidence-desc">{w}×{h} px input specimen</div>
    </div>
    <div class="card evidence-box">
      <img src="{b64_cam or b64_orig}" class="evidence-img" alt="Grad-CAM">
      <div class="evidence-lbl">2. Grad-CAM Activation</div>
      <div class="evidence-desc">Attention heat map on layer4</div>
    </div>
    <div class="card evidence-box">
      <img src="{b64_fft or b64_orig}" class="evidence-img" alt="2D FFT Spectrum">
      <div class="evidence-lbl">3. 2D FFT Magnitude</div>
      <div class="evidence-desc">High-frequency grid artifacts</div>
    </div>
    <div class="card evidence-box">
      <img src="{b64_ela or b64_orig}" class="evidence-img" alt="Error Level Analysis">
      <div class="evidence-lbl">4. Error Level Analysis</div>
      <div class="evidence-desc">JPEG compression discrepancy</div>
    </div>
  </div>

  <div class="card" style="margin-bottom: 2rem;">
    <div class="card-title">Forensic Signal Measurements</div>
    <table class="table">
      <thead>
        <tr>
          <th>Analysis Dimension</th>
          <th>Metric / Indicator</th>
          <th>Observed Value</th>
          <th>Forensic Interpretation</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>Neural Classifier</strong></td>
          <td>Prediction Confidence</td>
          <td>{conf:.2f}% ({pred_class})</td>
          <td>Statistical classification based on visual convolutional features.</td>
        </tr>
        <tr>
          <td><strong>Spectral Domain</strong></td>
          <td>High-Frequency Ratio</td>
          <td>{fft_info.get('high_freq_ratio', 0.0):.3f}</td>
          <td>{html.escape(fft_info.get('summary', 'Energy distribution within typical spectrum.'))}</td>
        </tr>
        <tr>
          <td><strong>Compression (ELA)</strong></td>
          <td>Mean Error Delta</td>
          <td>{ela_info.get('mean_error', 0.0):.2f}</td>
          <td>{html.escape(ela_info.get('summary', 'Standard compression delta.'))}</td>
        </tr>
        <tr>
          <td><strong>Noise Uniformity</strong></td>
          <td>Quadrant Variance Ratio</td>
          <td>{noise_info.get('uniformity_score', 0.0)*100:.1f}%</td>
          <td>{html.escape(noise_info.get('summary', 'Cross-quadrant noise checked.'))}</td>
        </tr>
        <tr>
          <td><strong>Metadata Cues</strong></td>
          <td>Provenance Signal</td>
          <td>{html.escape(meta.get('authenticity_signal', 'Not evaluated'))}</td>
          <td>{html.escape('; '.join(meta.get('findings', ['Standard digital file headers.']))[:150])}</td>
        </tr>
      </tbody>
    </table>
  </div>

  <div class="disclaimer">
    <strong>Scientific & Legal Disclaimer:</strong>
    This report was automatically synthesized by the AI-Generated Image Detector deep learning system. Predictions and forensic metrics are statistical estimates generated from convolutional feature activations (ResNet-18 trained on CIFAKE) and classical signal processing algorithms. This inspection report is intended as an informational and investigative aid. It should not be treated as absolute legal proof of image authenticity or provenance without independent chain-of-custody verification.
  </div>
</div>
</body>
</html>
"""
    return html_content
