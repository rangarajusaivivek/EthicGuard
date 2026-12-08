# EthicGuard

Privacy-aware, explainable NLP framework for insider threat detection.

## Status: under rebuild

The v4 manuscript's experimental results are unverifiable — the original
code was lost — and no results are claimed here. The pipeline is being
re-implemented and re-run on the CERT Insider Threat Dataset r6.2.
Results will be published here only once they are verified from a live run.

## What this is

A three-stage framework:

1. **Multi-modal NLP feature extraction** — RoBERTa email embeddings
   plus structured log features (HTTP, file access, logon events),
   fused per user per day.
2. **Differential privacy** — feature-level Gaussian mechanism
   (epsilon = 1.0, delta = 1e-5).
3. **Detection + explanation** — Isolation Forest + fine-tuned RoBERTa
   ensemble, with SHAP explanations for every flagged alert.

## Paper

Sole author: Sai Vivek Rangaraju (Independent Researcher).
Target venue: IEEE Access. The paper is queued behind three other
papers; the rebuild starts after those are out. The v4 manuscript is
not submitted anywhere.

## Dataset

CERT Insider Threat Dataset r6.2 — obtain it from Carnegie Mellon
University / SEI. No dataset media is redistributed in this repository.
