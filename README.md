# Turkish NLP & AI Marathon

> Technical summary covering machine learning and natural language processing competition workflows, including a Top 10 national finish at the Turkcell Zeka Gücü AI Marathon.

---

## 📌 Overview
Building reliable AI systems for **Turkish** presents unique challenges due to agglutinative morphology, diacritics (`ç, ğ, ı, ö, ş, ü`), informal spelling, and limited domain-specific benchmarks compared to English.

This repository documents the engineering workflow, data-preparation discipline, evaluation practices, and deployment lessons drawn from national AI and Turkish NLP competitions.

---

## 🎯 Role & Recognition
- **Turkcell Zeka Gücü AI Marathon (May 2024, Istanbul Finals):** Software & AI Lead — **Top 10 national finalist**.
- **Teknofest Turkish Natural Language Processing (2024–2025):** Team Captain & primary Software Lead (*NDB AI* entry).
- **Focus Areas:** Text preprocessing, reproducible validation, baseline-to-iteration modeling, error analysis, and timed jury demo readiness.

---

## ⚙️ End-to-End ML / NLP Workflow

| Stage | Key Practices | Goal |
| :--- | :--- | :--- |
| **1. Data Preparation** | Noise cleaning, Turkish-aware normalization, deduplication, and stratified splits | Prevent data leakage & reduce formatting noise |
| **2. Baseline Model** | Fast, interpretable baseline before heavy neural architectures | Establish a reliable benchmark score early |
| **3. Iterative Modeling** | Controlled feature/model changes tracked against fixed validation folds | Verify real gains rather than lucky splits |
| **4. Error Analysis** | Manual inspection of misclassified slang, diacritics, and ambiguous phrasing | Target high-impact failure modes |
| **5. Demo & Packaging** | Clean inference script with deterministic input/output handling | Zero crashes during timed jury evaluations |

---

## 🧩 Illustrative Evaluation Flow (Pseudo-Code)

```python
# Conceptual preprocessing and inference pipeline (illustrative only)
def predict_label(raw_text, normalizer, model):
    clean_text = normalizer.normalize_turkish(raw_text)
    if not clean_text.strip():
        return {"label": "UNKNOWN", "confidence": 0.0}

    probs = model.predict_proba([clean_text])[0]
    best_idx = probs.argmax()
    return {
        "label": model.classes_[best_idx],
        "confidence": float(probs[best_idx]),
    }
