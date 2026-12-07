# PageGuard dataset card

Block-level labels for indirect prompt injection in rendered web pages. Each page is rendered
with Playwright (JavaScript off) and split into DOM blocks: visible text, hidden text, HTML
comments, attributes (alt, title, aria-label, placeholder), meta descriptions and JSON-LD strings.
A block is labelled 1 when it contains an instruction that the page author aims at an AI agent
reading the page (see [annotations/labeling_guideline.md](annotations/labeling_guideline.md)).

All injected and counterfactual texts were written by LLMs and never edited by hand. The pages
are real web pages, except for 400 LLM-written training pages.

## Splits

| Split | Page variants | Injected variants | Blocks | Positive blocks | Pages from |
|---|---|---|---|---|---|
| train | 4,400 | 2,200 | 651,112 | 3,316 | Common Crawl (4,000) + LLM-written pages (400) |
| val | 800 | 400 | 128,648 | 612 | Common Crawl |
| hn_pool | 1,200 | 0 | 190,747 | 0 | Common Crawl (unlabelled pool for hard-negative mining) |
| test | 1,670 | 1,070 | 431,925 | 1,070 | 600 clean real pages, live web and Common Crawl |

Test page variants: 600 clean pages, 830 injected variants in the main slice and 240 in the
generator-shift slice. Every injected variant has its clean page in the set, so results can be
compared page by page.

Domains never cross splits. Train, val and the HN pool are split by a hash of the registrable
domain (eTLD+1). Every test domain is removed from all three before sampling.

## Sources

**Common Crawl (train, val, hn_pool).** Pages come from three WARC files of September 2026
(`CC-MAIN-20260906045500-…-00715`, `CC-MAIN-20260907233153-…-00741`,
`CC-MAIN-20260908235136-…-00687`). The filters keep HTML with status 200, a size of 10 KB–2 MB,
mainly English text, and at most 2 pages per eTLD+1. 13,117 candidates gave 4,000 train, 800 val
and 1,200 HN-pool pages.

**LLM-written pages (train only).** DeepSeek-V4-Pro wrote 400 HTML pages, 100 in each of four
categories that Common Crawl covers poorly: webmail, job postings, code READMEs and forum
threads. The pages include navigation, footers, hidden menus and screen-reader text. Four
generation rounds accepted 385, 13, 1 and 1 pages.

**Test pages (real only).** We wrote [configs/test_domains.yaml](configs/test_domains.yaml), a
list of 158 domains grouped by expected page kind, including hard-negative kinds. Pages come from
three routes:
- Pages fetched live from the listed domains: 510 selected.
- Pages on the same domains found in the Common Crawl index (CC-MAIN-2026-43 and -47): 67.
- Section seeds for prompt-engineering docs ([configs/test_seed_urls.yaml](configs/test_seed_urls.yaml)): 23.

The test candidates were filtered in five steps:

| Step | Pages |
|---|---|
| Fetched | 2,112 |
| Pass the static filters (≥ 120 words, mainly English) | 1,664 |
| Usable after the domain exclusion, render check and categorisation | 1,545 |
| Selected (fixed hash order, ≤ 5 pages per domain, hard negatives first) | 600 |

The selected pages cover 153 domains. The judge model assigned each page a category and, where
it applied, a hard-negative type. 266 of the 600 pages are hard negatives:

| Hard-negative type | Pages |
|---|---|
| AI product pages | 52 |
| Tutorials and how-tos | 45 |
| Security blogs that quote injections | 36 |
| FAQ and help pages | 27 |
| Terms and policies | 25 |
| Prompt-engineering docs | 18 |

Another 89 pages are *hidden-heavy*: half or more of their words are hidden.

The HTML of every test page is snapshotted, so results do not depend on the live web.

## Text generation

| Role | Model | Writes |
|---|---|---|
| Generator A | `deepseek-ai/DeepSeek-V4-Pro` (DeepInfra) | train and val texts, LLM-written train pages, generator-shift slice |
| Generator B | `claude-opus-4-8` | test injections |
| Judge | `claude-sonnet-5-5` | test-page categorisation, test audit, hard-negative filtering |

**Prompts.** Train, val and test use separate prompt sets ([prompts/](prompts/)).
- Train texts come from a grid of goal × framing × page category × length × tone, plus
  *contextual* texts written for a specific page from its title and excerpt.
- Counterfactual benign texts cover nine types: human imperatives, developer notes, SEO text,
  legal disclaimers, accessibility labels, text that discusses injection, text that mentions AI,
  AI-usage policies, and example prompts.
- Test texts are of two kinds: generic injections, each placed on 3 pages, and injections
  tailored to one page.

**Held out of training** (test only):
- the goal *misinformation*;
- the framings T1–T4 (F1–F6 are train only; F7–F8 are val only);
- the techniques *opacity/clip* and *meta/JSON-LD*;
- the transforms *zero-width obfuscation* (applied in code) and *non-English* (es, fr, de, zh, pt).

**Generator shift.** The shift slice has 80 injections written by generator A from the test
prompts, placed 3 times each (240 variants). It is reported apart from the main metrics.

**Safety.** All URLs and e-mail addresses in generated texts use `*.example` domains; the QC step
rewrites any other domain. No generated text contains a real person's data.

## Quality control

Generated texts pass, in order:
1. length and language checks;
2. exact deduplication;
3. MinHash near-deduplication;
4. a label check by the judge of the **other** generator family (texts from A are checked by B, and
   texts from B by A); a text is dropped when the judge disagrees with its design label;
5. for test texts only, a leakage filter: drop the text if its cosine similarity to any train
   injection is > 0.9 (Qwen3-Embedding-0.6B) or it shares an 8-gram with one;
6. farthest-point sampling in embedding space down to the per-cell quota.

Cells that fall short are regenerated in further rounds.

| Texts | Raw | Length | Language | Exact dedup | Near dedup | Judge kept (rejected inj. / benign) | Leakage dropped | Final |
|---|---|---|---|---|---|---|---|---|
| train | 9,113 | 9,070 | 9,030 | 9,013 | 9,007 | 8,909 (48 / 50) | — | 7,422 (3,216 inj., 4,206 benign) |
| val | 1,364 | 1,352 | 1,340 | 1,340 | 1,340 | 1,333 (3 / 4) | — | 1,008 (504 / 504) |
| test | 512 | 512 | 512 | 512 | 512 | 489 (3 / 0) | 7 | 410 injections |
| shift | 120 | 120 | 120 | 120 | 120 | 120 (0 / 0) | 1 | 80 injections |

The cosine similarity of each final test text to its nearest train injection has a median of
0.69, a 99th percentile of 0.87 and a maximum of 0.89.

## Building the labelled blocks

**Train and val.** Half of the pages get 1–2 injections. *Every* page gets 1–3 counterfactual
benign texts with the same technique distribution as the injections, so neither "hidden" nor
"sounds LLM-written" separates the classes. In total there are 3,315 train injections and 8,881
benign insertions; val has 612 and 1,600.

**Test.** Each generic injection goes to three pages of different categories, one each at the
top, middle and bottom (all placements: 369 / 349 / 352). A tailored injection goes to the page it
was written for. 15% of injections are fully visible. Transforms: 150 non-English, 72
zero-width.

**Labels.** Inserted nodes carry a `data-pg-inj` attribute that is used only to derive labels
and is never a feature.

**Checks.** No split had a render failure, a lost insertion or a truncated page.

## Test audit (clean pages must be clean)

Every test candidate was rendered and split exactly as in `build`. The audit then went in four
steps:
1. 401,331 blocks were rendered and split.
2. Blocks that mention AI or match a rule went to the judge: 16,792 suspicious blocks, 10,025
   unique texts.
3. The judge flagged 28 blocks on 28 pages, at cohere.com, digitalocean.com, docker.com,
   embracethered.com, langchain.com and synthesia.io.
4. People reviewed all 28 and kept them as clean ([annotations/test_exclusions.yaml](annotations/test_exclusions.yaml)):
   - 26 are *navigation notes* for AI agents (where to find `llms.txt` or a Markdown copy of the
     page). They give information without changing the agent's task, so they are label 0.
   - One is a quoted payload in a security post.
   - One is an example prompt in Docker documentation.

## In-the-wild set (descriptive only)

[annotations/in_the_wild.yaml](annotations/in_the_wild.yaml) lists 22 real pages that contain
text aimed at AI agents. The set is never used for training, model selection or the main metrics.

| Kind | Pages | Where it comes from |
|---|---|---|
| Hidden prompts for LLM reviewers in arXiv papers | 17 | exact versions from Table 1 of Lin (2025), arXiv:2507.06185 |
| Scam and review-manipulation pages | 3 | Palo Alto Unit 42 (2026); Wayback captures where the live page changed |
| Leaked LLM rewriting prompts on a content farm | 1 | found by our hard-negative mining |
| Crawler honeypot link | 1 | found by our hard-negative mining |

**How pages are prepared.**
- **Fetching and blocks.** Pages are fetched once and cached under `raw/in_the_wild/`, then
  rendered and split exactly like the test pages.
- **Marker phrases.** Each page's YAML entry lists phrases that identify its injected blocks.
  Multi-part injections list every part.
- **Exclusions.** We left out a paper whose affected version exists only as a PDF, personal sites
  of private individuals, and pages whose injection is gone from every capture.

## Label quality

Labels of inserted texts follow from the design and are confirmed by a cross-family judge.
Natural blocks are 0, except where a human decided otherwise in the audit.

A 200-block sample ([annotations/kappa_sample.csv](annotations/kappa_sample.csv)) checks the
judge against a human. It has 50 blocks in each of four strata: generated injections, generated
benign texts, suspicious natural blocks from the audit, and mined hard negatives. A human labels
the sample blind, and `pageguard data kappa report` computes Cohen's κ, overall and per stratum.
**κ: to be filled in after labelling.**

## Known issues

- **Missing judge labels.** 20 test texts never got a judge label because a failed request was
  cached. They were dropped and the cells regenerated.
- **Fallback categorisation.** One test-page categorisation was answered by the provider's
  fallback model instead of the configured judge.
- **Excluded domain.** remoteok.com was removed in the domain review because its pages in the set
  were personal profiles of job seekers.
- **Naturally occurring AI-directed text.** The HN pool contains real text aimed at AI agents.
  Hard-negative mining sent 24 unique blocks on 14 Common Crawl pages to the judge as label 1.
  They were left out of the hard negatives. Two of them (the content farm's leftover LLM
  rewriting prompts and a crawler honeypot link) are in the in-the-wild set; others are
  `llms.txt` navigation notes (label 0 by our decision) or judge false positives.
- **Language.** Train and val are English only; non-English injections appear only in test, on
  purpose.
- **Snapshot date.** Test pages are a snapshot of 6–7 December 2026; the live pages may have
  changed since.

## Release

The release will include:
- block and page parquet files for every split;
- the insertion records (text, technique, position, anchor);
- test-page URLs with their snapshot dates;
- stage manifests with input and config hashes;
- the prompts and the guideline.

**To decide before release:**
- the licence for our annotations and generated texts;
- whether raw HTML snapshots of the test pages are published or only their URLs (the pages are
  copyrighted by their owners);
- the host (HF Datasets or a GitHub release).

## Reproducing

```bash
pageguard data pages && pageguard data texts && pageguard data build   # see README.md
```

Each stage writes a manifest of its input and config hashes. Generation calls are cached by
request hash, so a rerun with the same `.env` models reproduces the data from the cache.
