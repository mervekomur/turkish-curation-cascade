# Turkish Web Curation Cascade

A two-stage, human-centric pretraining data curation cascade for Turkish web corpora (`FineWeb-2 / tur_Latn`), inspired by **Atlantic-CC** (Generative Curation) and **Human-Centered AI** principles.

> **Read the Full Technical Article:** [Read directly on GitHub (`article.md`)](./article.md)

## Pipeline Overview

- **Dataset:** 3,000 random Turkish web documents streamed from `FineWeb-2 (tur_Latn)` (split: 2,100 train / 450 validation / 450 test)
- **Teacher Model:** `gemini-3.5-flash-lite` grading each document on a **0–5 human-centric quality rubric** (0–2 dropped, 3–5 kept)
- **Stage 1 (CPU Gate):** `Model2Vec` (`minishlab/potion-multilingual-128M`) static embedding filter to drop obvious noise cheaply
- **Stage 2 (GPU Verifier):** `BERTurk` (`dbmdz/bert-base-turkish-cased`) fine-tuned for 3 epochs for contextual verification

## Data Audit Findings (N = 3,000)

- **44.8% (1,343 docs) — Noise, SEO & Bad MT (Scores 0–2):** 157 raw spam/noise (5.2%), 643 SEO/degraded MT (21.4%), and 543 shallow clickbait (18.1%)
- **54.9% (1,647 docs) — Informative & High Quality (Scores 3–4):** 1,234 standard informative (41.1%) and 413 high quality (13.8%)
- **0.33% (10 docs) — Deep Human Insight (Score 5):** Rare original reasoning, personal essays, and specialized craft

## Test Set Benchmark (N = 450)

| Method | Accuracy | F1 Score | Precision | Recall | Latency (s) | BERTurk GPU Load |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1 Only: Model2Vec (CPU)** | 78.67% | 0.7983 | 0.8370 | 0.7631 | 11.945 | 0.0% |
| **Stage 2 Only: BERTurk (GPU)** | **86.22%** | **0.8740** | 0.8848 | **0.8635** | 15.495 | 100.0% |
| **Cascade (τ₁ = 0.15)** | 85.78% | 0.8667 | 0.9004 | 0.8353 | **10.872** | **66.7%** |
| **Cascade (τ₁ = 0.25)** | 84.67% | 0.8535 | **0.9054** | 0.8072 | 11.815 | **59.3%** |

### Key Takeaways
- **Compute vs. Quality Sweet Spot (`τ₁ = 0.15`):** Cuts BERTurk GPU load by **33.3%** while staying within **0.44 points** of full-GPU accuracy (`85.78%`) and lifting Precision above 90% (`0.9004`).
- **Blind-Spot Audit (`τ₁ = 0.25`):** Manual inspection of the 37 Stage-1 early drops revealed both **lexical curation bias** (unconventional essays and craft blogs penalized for unusual vocabulary) and **teacher over-scoring** (fluent commercial SEO copy caught by Stage 1).

## Repository Structure

- `tr_web_curation_cascade_v1.ipynb` — End-to-end Google Colab notebook (FineWeb-2 streaming, Gemini teacher labeling, Model2Vec & BERTurk training, threshold sweep, and early-drop audit)
- `article.md` — Full engineering write-up and qualitative audit findings

## Reproducibility

Open `tr_web_curation_cascade_v1.ipynb` in Google Colab, add your `GEMINI_API_KEY` to Colab Secrets, and run the cells sequentially.
