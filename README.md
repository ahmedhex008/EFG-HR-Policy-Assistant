# HR Policy RAG Chatbot

A small, evidence-grounded question-answering system built for the EFG Holdings Data Scientist technical Assessment.

## Requirements mapped to the screener

- Python backend API: FastAPI
- Simple frontend: Streamlit
- 10 provided HR policy Markdown documents
- Answers include source document and section
- Explicit refusal for questions not supported by the policies
- Retrieval evaluation: Recall@K, Precision@K, MRR
- Generation evaluation scaffold: correctness, faithfulness, relevance, refusal correctness
- Secrets loaded from environment variables

## Architecture

```text
Markdown policies
    -> section-aware chunks + metadata
    -> BGE-small embeddings -> ChromaDB
    -> BM25 lexical index

Question
    -> dense retrieval + BM25
    -> Reciprocal Rank Fusion (RRF)
    -> top 4 evidence chunks
    -> retrieval confidence gate
    -> grounded LLM generation
    -> answer + sources
```

## Why these choices?

### Section-aware chunking
The supplied documents are Markdown policies have semantic structure with meaningful `##` and `###` sections. The implementation keeps each policy section as a retrieval unit instead of cutting text at arbitrary character counts. This preserves policy rules with their headings and avoids separating a threshold from the condition that explains it.

### BAAI/bge-small-en-v1.5
A small open-source sentence-transformer is sufficient for this small English corpus and avoids a paid embedding API. It is also reproducible because the exact model name is specified in `.env.example`.

### ChromaDB
-The corpus is only ten short policy documents, so a local persistent vector store is enough. it also store metadata, do similarity search. A managed vector database would add operational complexity without a demonstrated benefit for this assessment.

-No need for credentials, server deployment, and cloud infrastructure.

### Structured Prompting
-Organize the prompt into clearly defined sections giving: Role, Rules, Task, Context, Question.

-This is extremely useful for RAG because it makes your prompt easier to mantain and modifey.

### BM25 + dense retrieval
HR policies contain both semantic concepts and exact terms like "30 calendar days", numbers like "40 hours", thresholds and phrases. Dense retrieval handles paraphrases; BM25 helps exact matching. Combining them is more robust than relying on only one retrieval signal.

### Reciprocal Rank Fusion
-Dense and BM25 scores are on different scales, so raw score averaging is not appropriate without calibration. RRF combines rankings rather than assuming comparable score distributions.

-For example: Dense score = 0.81  BM25 score = 7.42    You shouldn't simply do: 0.81 + 7.42
Instead I use: RRF score = 1 / (k + rank)

### No mandatory cross-encoder reranker
A cross-encoder can improve ranking, but this corpus is small and the assessment is time-bounded. Adding another model increases setup time and latency. It is listed as a possible next improvement and should only be adopted if evaluation shows a measurable gain.

### Refusal strategy
The system has two safeguards. First, retrieval has a configurable minimum dense-similarity gate. Second, the generation prompt requires the model to answer only from supplied evidence and to refuse when evidence is insufficient. This is especially important for policy questions because confident unsupported answers are worse than a clear refusal.

### FastAPI + Streamlit
FastAPI gives the requested backend/frontend split. Streamlit is deliberately used for the frontend because the screener says the UI does not need to be polished.

## Setup

### 1. Create environment

```bash
python -m venv .venv
# Windows
.venv\\Scripts\\activate
# source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure secrets

Copy `.env.example` to `.env` and add your Groq API key. Never commit `.env`.

### 4. Build the vector index

From the project root:

```bash
uvicorn backend.main:app --reload
```

Then call:

```text
http://localhost:8000/docs?utm_source=chatgpt.com
```

The first embedding-model run downloads `BAAI/bge-small-en-v1.5` automatically. Model weights are not committed to the repository. The default Groq generation model is `openai/gpt-oss-20b`; the model is configurable through `LLM_MODEL`.

### 5. Run frontend

In another terminal:

```bash
streamlit run frontend/app.py
```

## API

### Health

```text
GET /health
```

### Ingest

```text
POST /ingest
```

Rebuilds the local Chroma collection from the current Markdown files.

### Ask

```text
POST /ask
Content-Type: application/json

{"question":"How many annual leave days do I get after 6 years?"}
```

The response contains the answer, supporting sources, and retrieval diagnostics.

## Evaluation

The evaluation set is in `evaluation/questions.json`. It includes answerable questions and deliberately unanswerable questions.

After ingestion:

```bash
python -m evaluation.retrieval_eval
```

For generation review:

```bash
python -m evaluation.generation_eval
```

The generation evaluator now produces deterministic scores for correctness,
faithfulness to retrieved text, answer relevance, and refusal correctness.
The labelled reference answers and required facts are stored with each question
in `evaluation/questions.json`. To save a machine-readable report:

```bash
python -m evaluation.generation_eval --output evaluation/generation_report.json
```

The retrieval evaluation reports Recall@4, Precision@4 and MRR@4 because the production pipeline returns four final evidence chunks. During development, compare dense-only, BM25-only and hybrid retrieval on the same questions before claiming that hybrid retrieval is better.

For generation, review each answer for:

1. correctness
2. faithfulness to retrieved context
3. answer relevance
4. refusal correctness for unanswerable questions
5. source attribution

## Known limitations

- The refusal threshold is a configurable heuristic and should be calibrated on a larger evaluation set.
- The current generation path uses a Groq API model; availability of a specific model can change, so `LLM_MODEL` is configurable.
- BM25 is rebuilt in memory when the API process starts.
- The system does not implement authentication or production observability because they are outside the assessment scope.
- There is no cross-encoder reranker in the baseline because the corpus is small and latency/setup cost matters in a six-hour exercise.

## What I would do with more time

1. Expand the gold evaluation set and calibrate the refusal threshold.
2. Compare dense-only, BM25-only, hybrid and hybrid+rereanker quantitatively.
3. Add a cross-encoder reranker only if it improves Recall/MRR or answer faithfulness.
4. Add automated generation evaluation with a carefully constrained judge and a small manually audited benchmark.
5. Add request tracing, latency/token metrics and regression tests.
6. Add Docker and a production vector-store deployment only if deployment were required.
7- Hydra for configuration.
8- Using DVC and Dagshub for storing the data.

## AI assistance 

AI assistance was used for implementation planning, code drafting/review, and documentation structure. The source documents, requirements, retrieval design decisions, evaluation criteria.(Using Chatgpt)

t ## screenshots for the chatbot

![HR Policy assistant](chatbot generation test\Working1.png)

![HR Policy assistant](chatbot generation test\Working2.png)

![HR Policy assistant](chatbot generation test\\Hallucinate1.png)