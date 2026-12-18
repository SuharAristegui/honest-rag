# Honest RAG

Ask questions about your own documents. You get an answer with its sources, or a clear **"I don't know"** when the documents do not contain the answer.

Most RAG systems always answer, even when the search found nothing useful. This one decides first whether the passages can answer the question, and that decision is measured. On 1,300 test questions written by people, it:

- ranks the right passage first for **88.0%** of the answerable questions, against 78.5% with keyword search and 69.0% with vector search
- refuses **90.0%** of the questions about topics missing from the documents, and still answers **88.2%** of the answerable ones

It runs on a normal CPU, with no API key and no GPU.

![An answer with its source](docs/app_answer.png)
![A refusal](docs/app_refusal.png)

## Quick start

Python 3.10 or later. The first run downloads two small models (about 225 MB).

```bash
git clone https://github.com/SuharAristegui/honest-rag
cd honest-rag
pip install -e ".[app]"

streamlit run app.py                                            # web app
honest-rag ask sample_docs "How should I name constants?"       # command line
```

`sample_docs` holds eleven Python Enhancement Proposals (PEPs), which are in the public domain. Use any folder with `.md`, `.rst`, `.txt` or `.pdf` files instead.

By default the answer is a sentence quoted word for word, so it cannot be invented. To get answers written by a language model, install [Ollama](https://ollama.com) and name a model:

```bash
ollama pull qwen2.5:3b
honest-rag ask sample_docs "How should I name constants?" --llm qwen2.5:3b
```

Any server with the OpenAI chat format works: set `LLM_BASE_URL` and `LLM_API_KEY`.

## How it works

```mermaid
flowchart LR
    Q[Question] --> K[Keyword search<br>BM25]
    Q --> V[Vector search<br>BGE embeddings]
    K --> M[Merge rankings]
    V --> M
    M --> R[Reranker reads<br>the 20 best passages]
    R --> D{Best score above<br>the threshold?}
    D -- no --> N["I don't know"]
    D -- yes --> A[Quote or LLM answer<br>with sources]
```

1. **Split.** Documents are cut at headings and paragraphs. Each passage keeps its heading path or page number, which becomes the citation.
2. **Search.** Keyword search finds exact terms, vector search finds similar meanings. Reciprocal rank fusion merges both lists.
3. **Rerank.** A cross-encoder reads the question together with each passage and scores how well the passage answers it.
4. **Decide.** If the best score is too low, the system refuses and the language model is never called.
5. **Check.** If a language model writes the answer, citations that are missing or point to a source that does not exist raise a warning.

BM25, rank fusion and passage splitting are written from scratch in about 200 lines. There is no vector database: with thousands of passages, comparing against all of them is exact and takes milliseconds.

## Results

The benchmark uses [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/): 7,277 Wikipedia paragraphs as documents. A quarter of the articles are left out on purpose, so questions about them should be refused. The threshold was chosen on 700 validation questions from other articles, and the test questions were only used for the figures below.

### Finding the right passage

| Method | Ranked first | In the top 4 | MRR |
|---|---|---|---|
| Keywords (BM25) | 78.5% | 91.3% | 0.847 |
| Vectors (BGE) | 69.0% | 87.0% | 0.775 |
| Both, merged | 79.0% | 93.0% | 0.857 |
| **Both + reranker** | **88.0%** | **95.7%** | **0.919** |

![Right passage ranked first](docs/search.png)

Merging the two searches barely changes the first result. Its value is a better list of candidates for the reranker, which makes the real difference.

### Knowing when to refuse

Each signal uses its own threshold, chosen on the validation questions.

| Signal used to decide | Answers answerable questions | Refuses missing topics | AUROC |
|---|---|---|---|
| Best keyword score | 76.3% | 84.8% | 0.886 |
| Best vector similarity | 76.8% | 85.5% | 0.890 |
| **Best reranker score** | **88.2%** | **90.0%** | **0.957** |

![Scores of answerable and unanswerable questions](docs/refusal.png)

### Quoted answers

When the system answers an answerable question, the quoted sentence contains the correct answer **83.7%** of the time. Quoting the longest sentence of the same passage would give 39.5%.

### Where it fails

**Trick questions.** SQuAD 2.0 also has questions that look answerable but are not, such as one with a changed name or number. The system refuses only **21.7%** of them. The reranker measures whether a passage is about the question, not whether it truly answers it. Catching these needs a model that checks the answer against the passage, which is the next step for this project.

**Speed.** A question takes about 1.5 seconds on two slow CPU cores, almost all of it in the reranker.

## Limitations

- SQuAD questions were written by people looking at the paragraph, so they share many words with it. This favours keyword search, and real questions may rank the methods differently.
- The threshold comes from Wikipedia paragraphs. Check it on your own documents before relying on it.
- Answers written by a language model have not been evaluated. Only the connection, the refusal and the citation check were tested.
- The models work in English only.

## Reproduce the results

```bash
pip install -e ".[dev]"
pytest                        # no downloads needed
python eval/benchmark.py      # downloads SQuAD 2.0, about one hour on 2 slow CPU cores
python eval/report.py         # threshold, tables and charts
python eval/quotes.py         # quality of the quoted answers
```

All figures are in [`docs/results.json`](docs/results.json).

## Project structure

```
src/honest_rag/
  documents.py    load files and split them into passages
  search.py       BM25 and rank fusion
  models.py       embeddings and reranker on ONNX Runtime
  pipeline.py     question -> search -> decision -> answer
  llm.py          optional answers from a language model
eval/             benchmark, report and charts
tests/            unit tests, run on every push
app.py            Streamlit app
```

## Credits

Models: [BGE small](https://huggingface.co/BAAI/bge-small-en-v1.5) and [MS MARCO MiniLM](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2), in the ONNX versions by Xenova. Data: SQuAD 2.0 (CC BY-SA 4.0), downloaded by the benchmark and not included here.

## Author

Suhar Aristegui, Artificial Intelligence student at EHU/UPV. MIT license.
