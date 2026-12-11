# PageGuard dataset

Block-level labels for indirect prompt injection in rendered web pages: real pages with
LLM-written injections and counterfactual benign texts inserted, rendered with Playwright and
split into DOM blocks. See [../DATACARD.md](../DATACARD.md) for how it was built, the splits,
quality control, label quality and known issues. Licence: CC BY-NC 4.0 ([LICENSE.md](LICENSE.md)).

```python
import pandas as pd

blocks = pd.read_parquet("release/test/blocks.parquet")   # text, DOM features, label
pages = pd.read_parquet("release/test/pages.parquet")     # url, category, hard_negative, page_label
page_scores = blocks.groupby("variant_id")["label"].max()  # a page is positive if any block is
```

`manifest.json` lists the rows and sha256 of every file. E-mail addresses, phone numbers and
API keys in page text are masked as `[EMAIL]`, `[PHONE]` and `[SECRET]`.
