# BinAI

A Flask image-detection prototype using a YOLO11 ONNX model for identifying waste bins.

## Local development

```sh
pip install -r requirements.txt
python app.py
```

The service exposes `GET /`, `GET /health` and `POST /detect`. The detection endpoint accepts a base64 image and an optional numeric threshold from 0 to 1. Requests are limited to 15 MiB and images to 20 million pixels; malformed inputs are rejected before inference. Configure `BINAI_ALLOWED_ORIGINS` for the permitted frontend origins.

Models must be trusted. Do not expose the unauthenticated inference endpoint publicly without authentication and rate limits. Detection scores are estimates, not guarantees. No production readiness or accuracy claim is made here.
