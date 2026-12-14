# I Read About Human-Centered AI and Ended Up Auditing 3,000 Turkish Web Pages

*How a rabbit hole from Stanford’s CS 329Z to Atlantic-CC led me to build a two-stage Turkish web curation cascade—and what the results actually mean for building better Turkish LLMs.*

I fell into this project by following a chain of questions.

A few weeks ago, I was digging through Stanford’s CS 329Z syllabus, Diyi Yang’s work at SALT Lab, and the ideas behind `humans&`. Everything there circled around a question I couldn't quite shake: what does it actually take for AI to stay grounded in human thought instead of smoothing everything into generic averages? Usually, we talk about that at the chat interface or the fine-tuning stage. Somewhere along the way, though, I started wondering about the floor underneath all of it—the raw web text models read before anything else.

That question pulled me into pretraining data curation, and eventually to **Atlantic-CC** and Michael Ryan’s work on **Generative Curation**. The idea caught my attention right away. Brittle heuristics like word counts or blocklists miss fluent spam and clumsy translations all the time, while paying a large LLM to read billions of pages is out of reach. Atlantic-CC solves this with a cascade: you take a strong teacher LLM's judgment on a small sample and distill it into smaller, faster student models. A tiny model drops the obvious junk on CPU, and only the uncertain middle passes to a heavier transformer.

My immediate thought was: *Wait—what happens if I point this exact setup at Turkish?*

Most data-curation experiments live in English. Yet anyone who browses the Turkish web regularly knows how noisy it feels: scraped forums, betting spam, SEO-stuffed product pages, and awkward English-to-Turkish machine translations that look grammatically passable at a glance but read like nobody ever actually wrote them. Instead of guessing how bad it was, I opened a Colab notebook to look inside.

---

## Step 1: Grading the Web for Human Depth, Not Just Clean Grammar

To get an unfiltered snapshot of what Turkish pretraining corpora actually contain, I streamed **3,000 random Turkish web documents** from **FineWeb-2 (`tur_Latn`)**.

The hardest design choice comes before writing any training code: *what counts as "good" text?* If you only filter for grammatical fluency and punctuation ratios, generic SEO blogs and decent machine translations sail right through. Because my starting point was Human-Centered AI, I designed a **0-to-5 quality rubric** and used **`gemini-3.5-flash-lite`** as the teacher model to score every document:

* **0 — Raw Noise / Spam:** Broken HTML remnants, gambling spam, scraped navigation menus, or incoherent fragments.
* **1 — SEO Filler / Degraded Machine Translation:** Keyword-stuffed affiliate copy or English articles mechanically translated into awkward Turkish.
* **2 — Shallow / Clickbait:** Thin listicles, repetitive aggregator posts, or low-effort tabloid blurbs.
* **3 — Standard Informative:** Clean news reporting, encyclopedic summaries, or straightforward factual writing.
* **4 — High Quality:** Well-structured technical guides, thoughtful essays, or rich domain explanations.
* **5 — Deep Human Insight:** Original reasoning, vivid literary voice, or specialized craft passed down by someone who clearly knows their subject firsthand.

---

## Step 2: What Actually Lives Inside 3,000 Turkish Web Pages?

When the teacher scores finished coming back, I stared at the distribution for a minute.

* **44.8% fell into noise, SEO filler, clickbait, or broken translation (1,343 docs):** 157 raw noise/spam (5.2%), 643 SEO/degraded MT (21.4%), and 543 shallow clickbait (18.1%). Nearly half of a random slice of already-crawled Turkish web text adds little more than static—or worse, teaches a model to write like an affiliate farm.
* **54.9% landed in standard-to-high informative writing (1,647 docs):** 1,234 standard informative pages (41.1%) and 413 high-quality guides or essays (13.8%)—the coherent prose that forms the workable backbone of a language model.
* **Only 0.33% reached Score 5:** Out of 3,000 pages, **just 10 documents** met the bar for original human depth.

Opening those 10 surviving documents made the numbers feel real. Among them were:
* A historical newspaper column (`hurriyet.com.tr`) walking through 1920s Thessaloniki demographics with sharp, original reasoning.
* An artisan’s personal blog (`tezhibgunlugum.wordpress.com`) teaching readers step-by-step how to draw *hataî* motifs in traditional Turkish *tezhip* (illumination).
* A sharp, humorous personal essay (`blog.milliyet.com.tr`) dissecting a quirk of everyday retail culture—asking why women's loungewear is trapped between cartoon pajamas and lacy lingerie with almost no plain, comfortable middle ground.

Pulling a traditional *tezhip* lesson and a biting cultural essay out from under 1,343 pages of web noise is the exact reason rule-based filters aren't enough. No regex rule knows the difference between a keyword-stuffed clothing listing and a writer mocking that exact industry.

---

## Step 3: Building the Two-Stage Curation Cascade

Scoring 3,000 documents with a teacher LLM is cheap. Scoring 300 million documents that way is not. To turn the teacher's judgment into something scalable on a single modest GPU, I framed the task as binary quality classification (dropping scores 0–2, keeping scores 3–5), split the labeled dataset into **2,100 train / 450 validation / 450 test** documents, and built a **two-stage distillation cascade**:

### Stage 1: The Fast CPU Gate (`Model2Vec`)
The first sieve uses **`minishlab/potion-multilingual-128M`**, a lightweight static embedding classifier trained on CPU. Because it avoids heavy attention layers, it can screen documents cheaply before a GPU ever wakes up. Its job isn't to make the final call on subtle prose—it only needs to drop unmistakable garbage.

### Stage 2: The Contextual Verifier (`BERTurk`)
Any document that clears Stage 1's confidence threshold (`P(high) ≥ τ₁`) moves on to **`dbmdz/bert-base-turkish-cased`**, fine-tuned on the same teacher labels for 3 epochs (batch size 16).

Before trusting the transformer on unseen data, I checked its learning curve closely to make sure it wasn't simply memorizing the 2,100 training pages. Both losses moved downward together without diverging:
* **Training Loss:** `0.411 → 0.280 → 0.214`
* **Validation Loss:** `0.375 → 0.344 → 0.329`
* **Validation F1:** `0.859 → 0.877 → 0.894` (reaching **0.948 ROC-AUC** by epoch 3)

Stopping at epoch 3 caught the model right where generalization peaked, before overfitting could creep in.

---

## Step 4: Benchmarking Speed Against Depth

Next, I evaluated four setups head-to-head on the held-out test set (**N = 450**): Model2Vec alone on CPU, BERTurk alone on GPU, and the two-stage cascade at two operating points (`τ₁ = 0.15` and `τ₁ = 0.25`).

| Method | Accuracy (%) | F1 Score | Precision | Recall | Latency (s)* | BERTurk GPU Load |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Stage 1 Only: Model2Vec (CPU)** | 78.67% | 0.7983 | 0.8370 | 0.7631 | 11.945 | 0.0% |
| **2. Stage 2 Only: BERTurk (GPU)** | **86.22%** | **0.8740** | 0.8848 | **0.8635** | 15.495 | 100.0% |
| **3. Cascade (τ₁ = 0.15)** | 85.78% | 0.8667 | 0.9004 | 0.8353 | **10.872** | **66.7%** |
| **4. Cascade (τ₁ = 0.25)** | 84.67% | 0.8535 | **0.9054** | 0.8072 | 11.815 | **59.3%** |

*\*Note on wall-clock latency: On a small N = 450 test batch in a shared Colab VM, the first Model2Vec call absorbs cold-start overhead (making standalone CPU timing look higher than subsequent warmed cascade runs). At web scale, **BERTurk GPU Load (%)** is the cleaner hardware-agnostic measure of compute savings.*

Sweeping the Stage-1 routing threshold from `0.05` to `0.35` maps out the exact Pareto frontier between GPU savings and recall:

| Threshold (τ₁) | BERTurk GPU Load (%) | Accuracy (%) | F1 Score | Recall | Early-Dropped Good Docs |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0.05 | 76.9% | 86.00% | 0.8712 | 0.8554 | 8 |
| 0.10 | 70.7% | 85.78% | 0.8678 | 0.8434 | 16 |
| **0.15** | **66.7%** | **85.78%** | **0.8667** | **0.8353** | **21** |
| 0.20 | 62.0% | 85.11% | 0.8589 | 0.8193 | 32 |
| **0.25** | **59.3%** | **84.67%** | **0.8535** | **0.8072** | **37** |
| 0.35 | 55.3% | 83.56% | 0.8391 | 0.7751 | 46 |

Three practical takeaways stand out from these numbers:

1. **Static embeddings alone hit a clear ceiling.** Model2Vec by itself tops out at **78.67% accuracy** and **0.7631 recall**. Turkish agglutinative morphology and subtle translation artifacts require full contextual attention to judge reliably.
2. **`τ₁ = 0.15` is the practical sweet spot.** Routing only **66.7%** of documents to BERTurk cuts GPU workload by a third and drops end-to-end latency by ~30% (`15.495s → 10.872s`), while sacrificing only **0.44 points of accuracy** (`86.22% → 85.78%`) and **0.0073 F1**—all while pushing Precision past 90% (**0.9004**).
3. **Aggressive gating maximizes precision at a recall cost.** Raising the gate to `τ₁ = 0.25` trims GPU load by **40.7%** (down to 59.3%) and reaches the highest Precision of any setup (**0.9054**), meaning 9 out of 10 approved documents match the teacher LLM—but at the cost of **37 early-dropped positive documents**.

---

## Step 5: The Blind-Spot Audit — What Gets Lost When Stage 1 Says No?

An aggregate F1 score hides the most important Human-Centered AI question: **what exact documents live inside those 37 early drops?**

In a cascade, a false negative at Stage 1 is permanent—if Model2Vec scores a document below `τ₁`, BERTurk never sees it. So I exported every teacher-approved document that Stage 1 rejected at `τ₁ = 0.25` (`model2vec_early_dropped_audit.csv`, **37 documents**) and read through them manually.

What I found was far more interesting than a simple list of model errors. The audit split cleanly into **two opposite failure modes**:

### 1. Real Human Voices Killed by Lexical Averages
Static embedding classifiers lean heavily on bag-of-words averages, which creates a clear bias against unconventional human writing:
* **A Score 5 essay killed at `P = 0.029`:** Remember the witty `blog.milliyet.com.tr` essay critiquing women's loungewear? Model2Vec gave it a **2.9% probability** of being high quality—dropping it even at the loosest threshold (`τ₁ = 0.05`). Because the text was full of retail vocabulary (*pajamas, polka dots, satin, store, cardigan*), a static embedding model saw an e-commerce product page and completely missed the sharp social satire.
* **A Turkish orthography essay killed at `P = 0.003`:** A personal blog post (`gunesintamicinde.com`) passionately defending proper Turkish spelling deliberately quoted common mistakes (*yalnış*, *herkez*, *egzost*) alongside raw reference links to the Turkish Language Association (TDK). Without contextual attention, Model2Vec read the intentional misspellings and URLs as broken text.
* **Informal orthography and indie criticism (`P = 0.13–0.15`):** An independent cinema festival guide covering Miyazaki, Ken Loach, and Michel Gondry (`berkkaffaf.com`, `P = 0.131`) and an expressive personal fashion-critique blog written in 2010s ASCII-fied Turkish without diacritics (`portlemi$`, `i$`, `P = 0.146`) were both penalized simply because they didn't look like formal news templates.

### 2. The Surprise Twist: Stage 1 Catching Teacher Over-Scoring
Auditing the CSV also caught the reverse. Several of the 37 "missed good documents" were actually fluent commercial boilerplate—such as a keyword-stuffed Sivas bus-ticket SEO page (`onlineotobusbileti.org`, `P = 0.154`) and a TripAdvisor hotel amenity listing (`P = 0.007`)—that `gemini-3.5-flash-lite` had generously scored as `3`, yet Model2Vec rightly rejected.

That double finding is the real lesson of data-centric auditing: fast statistical filters can quietly silence literary voice and informal dialect, *and* teacher LLMs themselves are noisy judges on borderline commercial prose. You only see either bias when you open the CSV and read the rejected rows.

---

## What Are These Findings Actually Good For?

Auditing 3,000 pages isn't just an academic exercise—the distribution and cascade pattern point to five concrete ways teams working with Turkish (and other morphologically rich languages) can use this approach right now:

1. **Slashing Pretraining and Continued-Pretraining Compute:** If ~45% of raw Turkish web scrapes are noise, SEO spam, or broken translations, blindly training on them burns GPU hours teaching the model habits you later have to undo in post-training. A CPU-first Model2Vec gate cuts 33–41% of GPU filtering load cheaply before heavy transformer passes begin.
2. **Fighting "Translationese" and Cultural Flattening:** Surface fluency filters routinely pass mechanically translated English blogs into Turkish corpora. Distilling a rubric that explicitly penalizes degraded MT and rewards native reasoning helps keep Turkish models anchored in authentic Turkish phrasing, history, and context.
3. **Targeted Upsampling and Mid-Training Annealing:** When genuine deep insight represents only **0.33%** of web traffic, uniform sampling drowns it out completely. A calibrated cascade lets researchers isolate that rare top tier and deliberately upsample it—or reserve it for the high-quality annealing phase at the end of pretraining.
4. **Cleaner Enterprise RAG and Web-Search Pipelines:** You don't need to train a foundation model from scratch to use this pattern. Any Turkish search index or RAG system that ingests web pages can place a lightweight Model2Vec → BERTurk gate right in front of its chunking and embedding pipeline to stop SEO farms from polluting retrieval results.
5. **Making Data Curation Auditable:** Logging Stage-1 early drops turns data filtering from a black box into an inspectable engineering step. Before locking in a multi-gigabyte dataset, teams can audit a few dozen early-dropped samples to verify whether their speed threshold is cutting spam—or quietly erasing literature, humor, and domain craft.

---

## Limitations & Next Steps

To keep these numbers honest, three constraints are worth stating upfront:

* **Teacher agreement is not human ground truth:** All accuracy and F1 metrics above measure agreement with `gemini-3.5-flash-lite`, not human annotators. As the blind-spot audit itself revealed, a single teacher LLM still occasionally over-scores fluent SEO copy. Validating a stratified subset with human annotators (and testing multi-teacher consensus) is the natural next step.
* **Sample size and temporal skew:** `N = 3,000` is a focused diagnostic sample rather than a web-scale run. In addition, many FineWeb-2 Turkish slices draw heavily from older Common Crawl dumps (`CC-MAIN-2013/2014`), whereas post-2023 Turkish web scrapes contain a much higher share of LLM-generated synthetic slop that warrants its own rubric criteria.
* **Downstream training validation:** This experiment stops at intrinsic classifier evaluation and qualitative auditing. The ultimate test is training a small Turkish language model on cascade-curated data vs. raw FineWeb-2 and measuring gains on perplexity and Turkish reasoning benchmarks.

---

## Open Code

Everything from this experiment—the FineWeb-2 streaming script, teacher scoring pipeline, Model2Vec and BERTurk training code, and threshold sweep benchmarks—is open-source and reproducible in Colab:

* **GitHub Repository:** [mervekomur/turkish-curation-cascade](https://github.com/mervekomur/turkish-curation-cascade)

What started as a reading detour into Human-Centered AI left me with a much sharper respect for the unglamorous work at the bottom of the AI stack. Before we ask how to align a model with human values, it helps to check how much actual human thought survived the filter in the first place.
