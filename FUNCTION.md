# Yield Trending Dashboard – Functional Overview

This document summarizes the runnable subset of the Yield Trending Dashboard. It focuses on the code paths, demo assets, and workflows required to execute the dashboard end to end.

## Purpose
- visualize wafer lots, simulated sensor data, and ML inferences in a Plotly/Dash UI
- demonstrate the classification pipeline that tags wafers by defect cluster and yields a confidence score
- provide hooks for data scientists to plug in alternative wafermap sources or updated models

## Major Components
- `app/core`: simulation utilities and analysis helpers that prepare wafer objects for the UI
- `app/data`: conversions/serializers (for example `pipeline.wafers_to_json`) used by the front end
- `app/models`: lightweight Keras demo classifier plus label map (`classifier_classes.npy`)
- `app/ui`: Dash layout/components for rendering yield trends, wafermaps, and key KPIs
- `scripts/train_classifier.py`: shows how classifiers are trained/retrained against labeled wafers

## Running Locally
1. `python3 -m venv venv && source venv/bin/activate`
2. `pip install -r requirements.txt`
3. `python -m app.main`

The included Keras model is intentionally small so it can be shared publicly. Swap in a production-grade model if you have one available; the loading hooks live in `app/models`.

## Notes
- The project expects configuration via environment variables or `.env` files; avoid hard-coded credentials.
- A compact demo classifier is bundled so the app runs out of the box; replace it with your production model if you need real data parity.
