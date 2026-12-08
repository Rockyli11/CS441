# PageGuard

Block-level detection of indirect prompt injection in web pages read by LLM browsing agents.
Every page is rendered with Playwright and split into DOM blocks: visible text, hidden text,
comments, attributes, meta and JSON-LD. A classifier scores each block, and the page score is
the maximum block score.

CS 441 (FA26) final project: Jiarui Li, Henry Ning.

## Layout

| Path | Contents |
|---|---|
| `configs/` | `taxonomy.yaml` (attack goals, framings, techniques, hold-outs), `data.yaml` (sizes, seeds), `models/` |
| `prompts/` | LLM prompt templates: `train/`, `val/` and `test/` are disjoint by design; `judge/` holds the judge prompts |
| `annotations/` | labeling guideline, in-the-wild pages, κ sample |
| `release/` | the released dataset (parquet); see [DATACARD.md](DATACARD.md) |
| `src/pageguard/` | `llm/` providers and cache · `web/` rendering and block extraction · `data/` pipeline stages · `models/` · `eval/` |
| `scripts/` | end-to-end drivers |
| `tests/` | extraction tests on HTML fixtures, one per hiding technique |
| `results/` | tables and figures used in the report |
| `data/` | symlink to the data disk; not tracked |

## Setup

```bash
conda create -p /path/to/pageguard/env python=3.11 -y
conda activate /path/to/pageguard/env
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[dev]"
python -m playwright install chromium
cp .env.example .env    # then fill in API keys and models
pageguard llm check     # one tiny request per LLM role
```

## Pipeline

```bash
pageguard data <stage> [--mini]   # pages (+ test audit), texts (+ QC), build, kappa, package
```

Each stage writes to `data/<layer>/` along with a `manifest.json` that records input and
config hashes. A stage is skipped when nothing it depends on has changed. LLM responses are
cached by request hash, so an interrupted run picks up where it stopped.

## Data

The dataset is in [release/](release/) and documented in [DATACARD.md](DATACARD.md): 4,400
train, 800 val and 1,670 test page variants (651k, 129k and 432k DOM blocks), a benign-insertion
test slice, the generated texts and the mined hard negatives.

## Results

Tables and figures used in the report are in [results/](results/); `pageguard tables` writes
the report tables to [results/tables/report/](results/tables/report/). On 600 clean and 830
injected real test pages, PageGuard (fine-tuned DeBERTa-v3-small) reaches 0.87–0.91 page TPR at
5% FPR (3-seed means), against 0.76 for TF-IDF + logistic regression and at most 0.13 for rules
and public prompt-injection classifiers.

## Licence

Code: MIT ([LICENSE](LICENSE)). Dataset in `release/`: CC BY-NC 4.0. Our generated texts,
labels, prompts and annotations: CC BY 4.0. See [DATACARD.md](DATACARD.md#release).
