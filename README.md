# Turkish Web Curation Cascade

A two-stage pretraining data curation cascade for Turkish web text (`FineWeb-2`), inspired by Atlantic-CC and Human-Centered AI principles.

- **Teacher Model:** `gemini-3.5-flash-lite` (0–5 human-centric quality rubric on 3,000 Turkish web docs)
- **Stage 1 (CPU):** `Model2Vec` (`potion-multilingual-128M`) fast static filter
- **Stage 2 (GPU):** `BERTurk` (`dbmdz/bert-base-turkish-cased`) contextual verifier
- **Key Finding:** 44.8% noise/SEO/bad MT vs. only 0.33% (10/3,000) deep human insight
