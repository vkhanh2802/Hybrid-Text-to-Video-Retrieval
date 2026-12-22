# KIS Framefinder

[![tests](https://github.com/vkhanh2802/Hybrid-Text-to-Video-Retrieval/actions/workflows/tests.yml/badge.svg)](https://github.com/vkhanh2802/Hybrid-Text-to-Video-Retrieval/actions/workflows/tests.yml)

[Tiếng Việt](README.vi.md)

Known-item search over video: describe a scene in Vietnamese or English, and the
system returns the matching keyframes with their video ID and timestamp. It was
built for the [HCMC AI Challenge (AIC)](https://aichallenge.vn/) and submits
answers to the DRES evaluation server used in the contest.

The configured corpus has **179,945 keyframes from 726 videos**.

![Search console](docs/images/search-console.png)

*The real interface with synthetic sample data. AIC frames are not redistributed here.*

## How it works

```mermaid
flowchart LR
    Q[Query VI / EN] --> P[LLM planner]
    P --> V[SigLIP2 image search<br/>Milvus]
    P --> B[BM25<br/>captions]
    P --> S[MiniLM<br/>FAISS captions]
    P -.optional.-> O[OCR text<br/>SQLite FTS5]
    V --> F[Weighted RRF]
    B --> F
    S --> F
    F --> E[Object evidence]
    O -.-> E
    E --> R[Qwen2.5-VL rerank<br/>top 20]
    R --> W[200 frames<br/>Web UI / DRES]
```

- **Query planning.** An LLM turns the query into strict JSON: English variants per
  search channel, entities, and an ordered event list. A second provider can take
  over when the first fails.
- **Hybrid retrieval.** Image, keyword, and semantic caption search run separately and
  are merged with weighted reciprocal rank fusion.
- **Event sequences.** For "A, then B, then C" queries, dynamic programming finds
  in-order frames within one video under a time-gap limit.
- **Video queries.** Short clips are sampled, encoded with SigLIP2, and can be fused
  with a text description.
- **Contest workflow.** The web app reads the current DRES task, discards results if the
  task changes mid-search, and shows the exact JSON before sending.
- **Split deployment.** Retrieval can run on a remote CPU worker over an SSH tunnel while
  the web app and GPU reranker stay on a laptop.

Design details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Results

SigLIP compared with SigLIP2 on 17 labelled Vietnamese queries, full fusion, reranker off:

| Visual model | Hit@1 | Hit@5 | Hit@20 | Hit@100 | MRR@100 |
|---|---:|---:|---:|---:|---:|
| SigLIP | 2/17 | 4/17 | 8/17 | 12/17 | 0.199 |
| **SigLIP2-384** | **4/17** | **8/17** | **11/17** | **14/17** | **0.329** |

This is a small internal test, not a contest score. Method, limits, and experiments
that did not help are in [docs/EVALUATION.md](docs/EVALUATION.md).

## Tech stack

Python 3.11, PyTorch, OpenCLIP, Transformers, Milvus, FAISS, SQLite FTS5, FastAPI,
plain HTML/CSS/JavaScript, Docker Compose, GitHub Actions.

## Quick start

You need Python 3.11, Docker, and FFmpeg (for video queries). The dataset, vectors, and
model weights are not included; see the [data layout](docs/data/DATASET.md) (Vietnamese).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[test]"
```

Run the tests. They need no dataset, GPU, or API key:

```powershell
python -m unittest discover -s tests -t .
```

With the data in `dataset/`, build the vector collection once:

```powershell
docker compose up -d
python -m tools.build_milvus build
```

Start the web app. The launcher asks for `GEMINI_API_KEY` if it is not set; use
`-Provider groq` for Groq:

```powershell
$env:KIS_DISABLE_VLM = "1"   # optional: skip the GPU reranker
.\scripts\start_kis.ps1 -Python ".\.venv\Scripts\python.exe"
```

Open <http://127.0.0.1:8000/?mode=manual> to search without DRES.

## Repository layout

| Path | Contents |
|---|---|
| `kis/` | Planner, retrieval, fusion, reranking, web API, DRES client |
| `web/` | Browser interface, no build step |
| `tools/` | Embedding, captioning, OCR, and index building |
| `config/` | Pinned model revisions and pipeline settings |
| `tests/` | Unit and interface tests |
| `scripts/` | Windows launchers |
| `docs/` | Architecture, evaluation, and data format |

## Data

Videos and keyframes belong to the AIC organisers and are not distributed with this
repository. Captions, vectors, and OCR text are model output, not official labels.
