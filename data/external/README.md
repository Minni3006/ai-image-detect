# data/external/

This directory is reserved for **additional training data** from sources
other than CIFAKE.

## Structure

```
data/external/
  real/           <-- additional real photographs
  ai_generated/   <-- additional AI-generated images
```

## Before adding images, document:

- Source (dataset name, URL)
- License (must permit research use)
- Class labels (how you know each image is real or AI-generated)
- Generator information (for AI-generated images, if known)

## Important

- Do NOT use copyrighted images without appropriate permission.
- Do NOT mix unlabelled or uncertain images into training data.
- Any model trained on this data must be evaluated separately from
  the official CIFAKE baseline.
- Never overwrite the official CIFAKE baseline results.
