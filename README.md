# Visa-Rules-Citation-RAG

Work-visa rules change often, and a confident wrong number (a salary threshold, a deadline) is worse than no
answer. This service answers questions about the UK Skilled Worker visa, the Dutch highly skilled migrant permit
and the EU Blue Card from the official pages only: every answer comes with the source paragraph, its address and
its date, and if the pages do not say it, the answer is "Not found in the documents."

![A question, the answer, and the highlighted source paragraph](docs/demo.gif)

*The local model, with the waiting time cut. The first question is one that it gets right: see the results for how
often it does not.*

It is not legal advice, and it does not judge anyone's eligibility.

```mermaid
flowchart LR
  subgraph offline [Built once]
    P[23 official pages] --> M[Dated Markdown] --> C[365 paragraphs<br/>split by heading]
  end
  Q[Question] --> B[BM25]
  Q --> D[Embeddings]
  C --> B & D
  B & D --> F[Rank fusion<br/>top 20] --> R[Cross-encoder<br/>top 5]
  R -- "score below threshold" --> N[Not found in the documents]
  R --> L[Language model<br/>drafts an answer]
  L -- "abstains" --> N
  L --> G{Are its numbers and<br/>words in one paragraph?}
  G -- no --> N
  G -- yes --> A[Answer, verbatim quote,<br/>address, date]
```

## Results

**The model is small, on purpose.** The answers were written by OCC-RAG-0.6B, a very small model that runs on a laptop. It is the bottleneck, not the search: in all 10 questions that the service failed, the right paragraph was among the five. I expect a stronger model to do better, but that was not measured.

<!-- ablation -->
| Pipeline | Recall@5 | Correct answers | Wrong answers | Invented answers | Citation correct |
|---|---|---|---|---|---|
| Semantic search only, no citations (baseline) | 91.4% | 45/58 (77.6%) | 5/58 | 1/20 | n/a |
| + lexical search, fused | 94.8% | 47/58 (81.0%) | 4/58 | 1/20 | n/a |
| + re-ranking | 100.0% | 48/58 (82.8%) | 6/58 | 1/20 | n/a |
| + citation and refusal rules (the service) | 100.0% | 48/58 (82.8%) | 5/58 | 1/20 | 88.7% |
<!-- /ablation -->

The gold set has 78 questions. "Correct" means that every key fact of the reference answer is in the answer.
"Invented" means that a question the pages do not answer got an answer. "Citation correct" means that the cited
paragraph is one that was marked as evidence when the question was written.

<!-- findings -->
- **The full service beats the baseline, but not by a proven margin.** 48 against 45 correct answers of 58. The 95% intervals (71-90% and 65-86%) overlap.
- **The language model is the bottleneck, not the search.** Of the 10 questions the service failed, 10 had the right paragraph among the five. It gave a wrong answer to 5 and refused 5.
- **It refused 19 of 20 questions that the pages do not answer** (95% interval 76-99%) and invented an answer to 1.
- **Numbers:** 43 of the 44 numbers in its answers appear character for character in the retrieved paragraphs. All of them match by value, because the service drops the rest. Quotes that are exact copies of the source: 100.0%.
- **Speed and cost:** median 14.5 s of model time, 883 tokens in and 268 out, $0. Measured on an 8 GB M1 laptop that was busy with other work.
<!-- /findings -->

<!-- graders -->
Against 32 hand-labelled answers, key-fact matching agreed on 100.0% (after the number fix described below, which one disagreement led to) and the local model as a judge on 84.4% (kappa 0.58). The judge caught 8 of 8 further answers known to be wrong, but it rejected correct ones too. That is why the tables use key-fact matching.
<!-- /graders -->

### Negative control

If the answers really come from the retrieved text, giving each question the paragraphs of another question must
break them.

<!-- controls -->
| Control | Correct answers | Wrong answers | Invented answers |
|---|---|---|---|
| Re-ranked paragraphs, no rules | 48/58 | 6/58 | 1/20 |
| Same, paragraphs swapped between questions | 2/58 | 2/58 | 0/20 |
| Full service | 48/58 | 5/58 | 1/20 |
| Same, paragraphs swapped between questions | 2/58 | 1/58 | 0/20 |
<!-- /controls -->

They do break. The few answers that stay correct are cases where the other question's paragraphs happened to hold
the evidence too. Without evidence the model mostly refuses instead of answering from memory.

## Run it

You need [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com). The first run downloads about 450 MB of
models. No key, no cost. The results here were measured with Ollama 0.9.6; newer versions (seen with 0.40.25) leave out
the marks between the model's reasoning and its answer, and the program reads both forms.

```bash
uv sync
ollama create visa-rules-occ -f Modelfile
uv run visa-rag serve        # http://127.0.0.1:8000
```

From the command line: `uv run visa-rag ask "How long is a Skilled Worker visa valid?"`. Over HTTP:

```bash
curl -s localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "How long is a Skilled Worker visa valid?"}'
```

Reproduce the numbers:

```bash
uv run evals/run.py --retrieval-only   # search only, about a minute
uv run evals/run.py                    # all pipelines, about 90 minutes on a busy M1 laptop
uv run evals/judge.py evals/results/golden-visa-rules-occ.json
uv run evals/report.py                 # writes the tables in this file
```

CI compares the stored answers of the full service with the accepted ones in `evals/baseline.json`, question by
question, through [Evaluation-Dashboard-RAG](https://github.com/ozeripek84/Evaluation-Dashboard-RAG). A new
measurement that is worse beyond chance turns the build red. `uv run evals/gate.py --accept` accepts new answers.

## Bring your own model

<!-- model -->
The repository holds no key. The default is a free local model through Ollama. To use another one, copy
`.env.example` to `.env` and fill in one of these.

Any service or local server with an OpenAI-compatible API (it must support JSON-schema output):

```bash
LLM_PROVIDER=openai
LLM_MODEL=<model id>
OPENAI_BASE_URL=<address ending in /v1>
OPENAI_API_KEY=<your key, or any word if the server needs none>
```

Anthropic:

```bash
LLM_PROVIDER=anthropic
LLM_MODEL=<model id>
ANTHROPIC_API_KEY=<your key>
```

Another model in Ollama: `LLM_MODEL=<name>` alone.

The results above were measured with `visa-rules-occ`, the local default, on 2026-12-24, and say nothing about
other models. One command measures yours:

```bash
uv run evals/run.py
```

It sends the 78 questions through 6 pipelines, prints the scores and writes
`evals/results/golden-<model>.json`. The tests run each of these paths against a fake server. No hosted model has
been called for real.
<!-- /model -->

## Design decisions

**The model does not write quotations.** It drafts a short answer. Code then looks for one retrieved paragraph that
contains every number and most of the words of each sentence, and cuts the quote out of the document itself. A
sentence without such a paragraph is dropped. So a quote cannot be misquoted, and a number that is neither in the
paragraph nor in the question cannot reach the user.

**Numbers are compared by value.** The Dutch pages write `€5.942,00`, the model writes `€5,942`, and "three months"
is "3 months". All are normalised before the comparison.

**A rule and its exception stay together.** Pages are split along their headings, and the largest section that fits in
220 words becomes one paragraph. A list keeps its introductory sentence. A chunk that says "you can" without the
"unless" below it would be quoted correctly and still mislead.

**A small model trained for this job.** [OCC-RAG-0.6B](https://huggingface.co/occ-ai/OCC-RAG-0.6B-GGUF) (MIT, 397 MB
quantised) was trained to answer from supplied sources or to abstain. It runs on a laptop CPU.

**No vector database.** 365 vectors are one NumPy file and one matrix product.

**The log holds no questions.** People type personal circumstances into a visa assistant. Each request logs time,
tokens, cost, outcome and the *length* of the question.

## What did not work

- **The citation and refusal rules did not raise accuracy.** This model already abstains on its own, so the
  baseline refuses as well as the full service does. On the development set no threshold in the sweep changed a
  single answer. What the rules add is a checkable quote under every answer, and a stop for damaged numbers.
- **The rules cannot see a right number from the wrong row.** Asked how much a *partner* must show, the model
  answers £1,270, the amount for the applicant. The number is in the source, so the check passes. The one invented
  answer is of the same kind: a salary figure given as the skills charge.
- **Two bugs in the number check, found by reading the test answers.** The model wrote `€5.080,000` for
  `€5.080,00` and the check let it pass. The EU page writes `81 851` and the check rejected a correct `81,851`. Both
  are fixed, and the tables show the scores after the fixes. The first fix cost every pipeline one answer that had
  counted as correct, the second gained the full service one. The model's outputs were not regenerated.
- **One answer key was too strict.** To a question that starts with "How many years", the key accepted "5 years" but
  not "5". It was corrected after the first answers were in.
- **Ollama's automatic prompt template.** It left out one marker from the model's own template, and the model looped
  on a word until it ran out of tokens. The fix is the ten-line `Modelfile`.
- **The main Dutch page.** The IND page on highly skilled migrants shows its rules only after a questionnaire. The
  text here comes from the IND's own brochure (PDF) instead.

## Limits

- The gold set is 78 questions (58 with an answer, 20 without), written by reading the pages first. Questions from
  real users would be phrased less like the source, so expect lower recall on them.
- The questions, the reference answers and the hand labels were made by an AI assistant (Claude) working on this
  repository. No immigration expert has checked them.
- The answers depend on wording. "How much does the first application for a highly skilled migrant residence permit
  cost in the Netherlands?" gets €423. "What does a first residence permit as a highly skilled migrant cost in the
  Netherlands?" gets a refusal, although the same table is found.
- A short answer can mislead even with the right quote below it. Asked how many hours a second job may take, the
  model says "more than 20 hours a week". The page says that *above* 20 hours the visa has to be updated.
- Key-fact matching does not penalise a missing condition. "£41,700" counts as correct although the rule continues
  "or the going rate, if that is higher". The quote below the answer shows the condition, the answer does not.
- The pages were copied on 2026-12-24 and are not refreshed on their own. `uv run --group fetch visa-rag fetch`
  downloads them again.
- Not measured: real user traffic, behaviour under load, languages other than English, any hosted model.

## Sources and licences

| Source | Pages | Licence |
|---|---|---|
| [GOV.UK, Skilled Worker visa](https://www.gov.uk/skilled-worker-visa) | 14 | [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/) |
| [IND, the Dutch immigration service](https://ind.nl/en) | 8 | [Reuse allowed with source mentioned](https://ind.nl/en/proclaimer) |
| [European Commission, EU Blue Card](https://home-affairs.ec.europa.eu/) | 1 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

Contains public sector information licensed under the Open Government Licence v3.0. The text was converted to
Markdown, and navigation was removed. Each file in `data/corpus` names its address, licence, date and checksum. The code
is under the [MIT licence](LICENSE).

This is an independent portfolio project. It is not affiliated with these authorities, and it contains no system or
data of any employer.
