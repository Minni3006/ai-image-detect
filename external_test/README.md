# external_test/

This directory holds images for **qualitative real-world demonstration only**.

These images are COMPLETELY SEPARATE from the official CIFAKE evaluation.
Results here are NOT comparable to the official CIFAKE test metrics.

## Structure

```
external_test/
  real/           <-- real photographs (camera, stock photo, etc.)
  ai_generated/   <-- images known to be AI-generated
```

## Usage

```bash
python src/evaluate_external.py
```

## Requirements

- Images must have reliable ground-truth labels (you must know whether each
  image is real or AI-generated).
- Do NOT mix these images into CIFAKE training or official CIFAKE evaluation.
- Document the source and license of each image.

## Supported formats

JPG, JPEG, PNG, WEBP

## Important

Results from this directory are labelled:
  "External evaluation — separate from official CIFAKE results."

They are qualitative demonstrations, not statistically valid benchmarks.
