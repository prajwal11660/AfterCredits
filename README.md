# AfterCredits

**AfterCredits is a hybrid movie-to-book recommendation system.** It discovers
real titles from Open Library and a curated local catalog, retrieves candidates
with BM25/TF-IDF, then reranks them using CPU-friendly Bi-Encoder and
Cross-Encoder models. A Streamlit app and FastAPI endpoint expose the results
with transparent ranking evidence and a graceful lexical-only fallback.

## Architecture

```mermaid
flowchart LR
    M[Movie title and description] --> R[Stage 1: candidate retrieval]
    L[Local data/books.json] --> R
    O[Open Library concurrent search] --> R
    R --> S[BM25 + TF-IDF + title/subject evidence]
    S --> P[Top 20 candidate pool]
    P --> H[Stage 2: hybrid reranker]
    H --> B[Bi-Encoder cosine similarity]
    H --> C[Cross-Encoder relevance logit]
    H --> X[Weighted final ranking]
    P --> F[Lexical-only fallback]
    B --> X
    C --> X
```

### Two-stage retrieve-and-rerank

1. **Retrieve:** Open Library title, plot-keyword, and topic searches run
   concurrently and merge with `data/books.json`. BM25 uses document-length
   normalization; TF-IDF, subject overlap, and typo-tolerant title matching
   provide complementary evidence. The best 20 candidates proceed by default.
2. **Rerank:** The Bi-Encoder compares the movie and candidate descriptions;
   the Cross-Encoder scores each description pair. The final score combines
   normalized lexical, Bi-Encoder, and sigmoid-transformed Cross-Encoder
   signals (default weights 0.20 / 0.30 / 0.50). Cached profile embeddings are
   reused when available.
3. **Degrade safely:** If optional ML dependencies or model loading/inference
   are unavailable, the service returns the Stage 1 lexical ranking. Every
   result retains its source, source URL, matching terms, and score breakdown.

These are ranking signals, not probabilities or human-verified relevance
scores. Open Library coverage and book metadata affect the results. Movie
titles, descriptions, and derived search phrases are sent to Open Library.

## Setup

Python 3.10 or newer is required. From the repository root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The lightweight requirements support the API, Streamlit app, and graceful
lexical-only ranking. For full semantic ranking, install the optional ML stack:

```powershell
pip install -r requirements-ml.txt
```

The first ML request downloads the configured Sentence Transformers models:
`sentence-transformers/all-MiniLM-L6-v2` and
`cross-encoder/ms-marco-MiniLM-L-6-v2`. Both are cached by the runtime and
configured for CPU inference.

You can also install the package in editable mode with `pip install -e .`.

## Run the app

```powershell
python -m streamlit run src\aftercredits\app.py
```

Choose **hybrid**, **lexical**, or **neural_profile** from the ranking-mode
selector. The “Why this book?” expander shows the lexical, Bi-Encoder, and
Cross-Encoder evidence where applicable.

## FastAPI

```powershell
python -m uvicorn aftercredits.api:app --app-dir src --reload
```

Open `http://127.0.0.1:8000/docs`. `GET /health` reports service health.
`POST /recommendations` accepts:

```json
{
  "movie_title": "Game of Thrones",
  "movie_description": "Family drama with an ancient war between rival clans.",
  "top_k": 5,
  "ranking_mode": "hybrid"
}
```

`ranking_mode` accepts `hybrid`, `lexical`, or `neural_profile` and defaults to
`hybrid`. The response reports the effective ranking method, score breakdown,
matched terms, and source metadata for each recommendation.

## Profile cache

Profile artifacts are shared by the app, API, and build script at
`data/book_profiles.json` by default. Override the location consistently with
`AFTERCREDITS_PROFILE_PATH`.

```powershell
python scripts\build_book_profiles.py
python scripts\build_book_profiles.py --input data\books.json --output data\book_profiles.json
```

Story-profile generation skips optional emotion-classification and tone
inference by default. Those signals can be explicitly requested by calling
`create_story_profile(..., include_emotions=True, include_tone=True)`.

## Evaluation

Run the standard and hard relevance datasets side by side across lexical,
Bi-Encoder, and hybrid methods:

```powershell
python eval\benchmark.py
```

The command prints a Markdown table and writes machine-readable metrics to
`eval/results.json`. ML metrics are marked unavailable if the optional models
cannot be loaded.

| Dataset | Method | Pairwise Accuracy | NDCG@3 | MRR | Avg. latency (ms/query) |
|---|---|---:|---:|---:|---:|
| Standard | lexical | 0.733 | 0.957 | 0.900 | 0.5 |
| Standard | bi_encoder | 0.867 | 0.989 | 1.000 | 2424.0 |
| Standard | hybrid_rerank | 0.800 | 0.989 | 1.000 | 650.3 |
| Hard | lexical | 0.767 | 0.889 | 1.000 | 0.8 |
| Hard | bi_encoder | 0.767 | 0.907 | 0.900 | 110.8 |
| Hard | hybrid_rerank | 0.933 | 0.981 | 1.000 | 271.4 |

These are a local 5-query-per-dataset run; model loading is lazy and the first
query contributes to the latency average. Latency is hardware- and cache-
dependent. See [`eval/results.json`](./eval/results.json) for full precision.

## Tests

The offline suite mocks Open Library and ML model calls; it performs no
network requests:

```powershell
python -m unittest discover -s tests -v
```

## Repository layout

- `src/aftercredits/` — production modules
- `tests/` — offline API, retrieval, runtime, BM25, and reranker tests
- `eval/` — relevance datasets and benchmark harness
- `scripts/` — profile-cache generation
- `experiments/` — early scratchpad scripts
