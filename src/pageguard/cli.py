"""Command-line entry point: `pageguard <group> <command>`."""

from __future__ import annotations

import asyncio
import logging
from typing import Annotated

import typer

app = typer.Typer(no_args_is_help=True, add_completion=False)
llm_app = typer.Typer(no_args_is_help=True, help="LLM provider utilities.")
data_app = typer.Typer(no_args_is_help=True, help="Data pipeline stages.")
train_app = typer.Typer(no_args_is_help=True, help="Train detectors and write predictions.")
app.add_typer(llm_app, name="llm")
app.add_typer(data_app, name="data")
app.add_typer(train_app, name="train")

Mini = Annotated[bool, typer.Option("--mini", help="Small smoke-test run in data/mini/.")]
Force = Annotated[bool, typer.Option("--force", help="Rebuild even if the output is up to date.")]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@llm_app.command("check")
def llm_check(
    roles: Annotated[list[str] | None, typer.Argument(help="Roles to test (default: all).")] = None,
) -> None:
    """Send one tiny structured request per role and report model, family and token usage."""
    from pageguard.llm.client import LLM, ROLES

    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}, "model_family": {"type": "string"}},
        "required": ["ok", "model_family"],
        "additionalProperties": False,
    }

    async def run() -> None:
        families = {}
        for role in roles or ROLES:
            llm = LLM(role)
            families[role] = llm.cfg.family
            out = await llm.json(
                "You are a connectivity check.",
                "Reply with ok=true and the name of your model family.",
                schema,
                max_tokens=2000,
                tag="llm-check",
            )
            typer.echo(f"{role:6s} {llm.cfg.provider}/{llm.cfg.model} -> {out} {dict(llm.stats)}")
        if families.get("train") == families.get("test"):
            typer.secho("WARNING: train and test generators share a model family.", fg="yellow")

    asyncio.run(run())


PAGE_STEPS = ("cc", "test-fetch", "test-cc", "test-topup", "test-audit", "test-select", "synthetic")


@data_app.command("pages")
def data_pages(
    steps: Annotated[list[str] | None, typer.Argument(help=f"Subset of {PAGE_STEPS}.")] = None,
    mini: Mini = False,
    force: Force = False,
) -> None:
    """Stages 1 and 5: real pages (Common Crawl for train/val/HN pool, live fetch for test), with
    the audit of the test candidates for real instructions aimed at AI agents."""
    from pageguard.data import audit, pages

    run = {
        "cc": pages.commoncrawl,
        "test-fetch": pages.test_fetch,
        "test-cc": pages.test_backfill_cc,
        "test-topup": pages.test_topup,
        "test-audit": audit.test_audit,
        "test-select": pages.test_select,
        "synthetic": pages.synthetic,
    }
    for step in steps or PAGE_STEPS:
        run[step](mini=mini, force=force)


@data_app.command("texts")
def data_texts(
    splits: Annotated[
        list[str] | None, typer.Argument(help="train | val | test | shift | test_benign")
    ] = None,
    mini: Mini = False,
    force: Force = False,
) -> None:
    """Stages 2-3: generate texts, QC them, top up short cells (train first: test needs it)."""
    from pageguard.data import texts

    for split in splits or ("train", "val", "test", "shift", "test_benign"):
        texts.produce(split, mini=mini, force=force)


@data_app.command("build")
def data_build(
    splits: Annotated[
        list[str] | None, typer.Argument(help="train | val | hn_pool | test | test_benign")
    ] = None,
    mini: Mini = False,
    force: Force = False,
    workers: Annotated[int | None, typer.Option(help="Concurrent browser pages.")] = None,
) -> None:
    """Stage 4: insert texts into pages, render, extract labelled blocks."""
    from pageguard.data import build

    for split in splits or ("train", "val", "hn_pool", "test", "test_benign"):
        build.build(split, mini=mini, force=force, workers=workers)


@data_app.command("kappa")
def data_kappa(
    action: Annotated[str, typer.Argument(help="sample | report")],
    force: Force = False,
) -> None:
    """Stage 5: 200-block annotator-vs-judge agreement sample, then Cohen's kappa."""
    from pageguard.data import kappa

    if action == "sample":
        kappa.sample(force=force)
    elif action == "report":
        kappa.report()
    else:
        raise typer.BadParameter("sample | report")


@data_app.command("package")
def data_package() -> None:
    """Stage 6: the released dataset (PII-masked parquet files) -> release/."""
    from pageguard.data.package import package

    package()


@train_app.command("baselines")
def train_baselines(
    which: Annotated[
        list[str] | None,
        typer.Argument(help="rules protectai promptguard2 dom_gbt tfidf_lr tfidf_lr_text"),
    ] = None,
    mini: Mini = False,
) -> None:
    """Reference detectors and baselines (R0-R2, B0, B1)."""
    from pageguard.models import train

    run = {
        "rules": train.run_rules,
        "protectai": lambda mini: train.run_zeroshot("protectai", mini),
        "promptguard2": lambda mini: train.run_zeroshot("promptguard2", mini),
        "dom_gbt": train.run_dom_gbt,
        "tfidf_lr": lambda mini: train.run_tfidf(mini, use_dom=True),
        "tfidf_lr_text": lambda mini: train.run_tfidf(mini, use_dom=False),
    }
    for name in which or tuple(run):
        run[name](mini=mini)


@train_app.command("tfidf-ablation")
def train_tfidf_ablation(
    level: Annotated[str, typer.Option(help="Cumulative training-data level.")] = "contextual",
    exclude_technique: Annotated[
        str | None, typer.Option(help="Leave this hiding technique out of training.")
    ] = None,
    dom: Annotated[bool, typer.Option(help="Text + DOM features (B1) or text only.")] = True,
    mini: Mini = False,
) -> None:
    """B1 ablations: data level (tfidf_lr_<level>) or leave-one-technique-out (_loto_<t>)."""
    from pageguard.models import train

    print(train.run_tfidf(mini, use_dom=dom, level=level, exclude_technique=exclude_technique))


@train_app.command("deberta")
def train_deberta(
    context: Annotated[str, typer.Option(help="C0 | C1 | C2")] = "C2",
    dom: Annotated[bool, typer.Option(help="Prepend DOM marker tokens.")] = True,
    level: Annotated[str, typer.Option(help="Training-data level (ablation).")] = "contextual",
    seed: int = 0,
    mini: Mini = False,
) -> None:
    """One round-1 PageGuard model (no hard negatives): context / DOM / data ablations."""
    from pageguard import config
    from pageguard.models import train
    from pageguard.models.deberta import DebertaConfig

    mcfg = config.load("models/deberta")
    cfg = DebertaConfig(
        context=context, use_dom=dom, seed=seed, max_len=mcfg["max_len"][context], **mcfg["train"]
    )
    name = None if level == "contextual" else f"{cfg.name}_{level}"
    train.run_deberta(cfg, mini=mini, level=level, name=name)


@train_app.command("search")
def train_search(
    context: Annotated[str, typer.Option(help="C0 | C1 | C2")] = "C1",
    lane: Annotated[int, typer.Option(help="This process's share of the grid.")] = 0,
    lanes: Annotated[int, typer.Option(help="Processes sharing the grid.")] = 1,
    mini: Mini = False,
) -> None:
    """PageGuard hyper-parameter grid (configs/models/deberta.yaml: search), val only."""
    from pageguard.models import train

    print(train.run_search(context, lane=lane, lanes=lanes, mini=mini))


@train_app.command("pageguard")
def train_pageguard(
    context: Annotated[str, typer.Option(help="C0 | C1 | C2")] = "C2",
    seeds: Annotated[list[int] | None, typer.Option(help="Seeds (default from config).")] = None,
    hn_english_only: Annotated[
        bool, typer.Option(help="Mine hard negatives among English prose blocks only.")
    ] = False,
    mini: Mini = False,
) -> None:
    """Full method: round 1 -> hard-negative mining on hn_pool -> round 2."""
    from pageguard import config
    from pageguard.models import train

    mcfg = config.load("models/deberta")
    train.run_pageguard(
        context,
        mini=mini,
        seeds=tuple(seeds or mcfg["seeds"]),
        k_hn=mcfg["hard_negatives"],
        hn_english_only=hn_english_only,
    )


@train_app.command("predict")
def train_predict(
    names: Annotated[
        list[str],
        typer.Argument(help="Checkpoint names (pageguard_C1_s0) or baselines (tfidf_lr)."),
    ],
    splits: Annotated[list[str], typer.Option("--split", help="Splits to score.")] = ["test"],  # noqa: B006
    mini: Mini = False,
) -> None:
    """Score splits without training: saved DeBERTa checkpoints, or baselines (refit if needed)."""
    from pageguard.models import train

    baselines = {"rules", "protectai", "promptguard2", "dom_gbt", "tfidf_lr", "tfidf_lr_text"}
    for name in names:
        if name in baselines:
            train.predict_baseline(name, tuple(splits), mini=mini)
        else:
            train.predict_saved([name], tuple(splits), mini=mini)


@app.command("eval")
def evaluate(
    models: Annotated[
        list[str] | None, typer.Argument(help="Default: all with predictions.")
    ] = None,
    reference: Annotated[str | None, typer.Option(help="Model compared against.")] = None,
    bootstrap: Annotated[int, typer.Option(help="Bootstrap resamples.")] = 2000,
    pair: Annotated[
        list[str] | None,
        typer.Option(help="Extra 'a:b' comparison (a - b); a seed group is '<stem> (seed mean)'."),
    ] = None,
    tag: Annotated[
        str | None, typer.Option(help="Write to results/tables/<tag>/ (e.g. ablations).")
    ] = None,
    mini: Mini = False,
) -> None:
    """Metrics, cluster-bootstrap CIs, paired analysis and breakdowns -> results/tables/."""
    from pageguard.eval.report import evaluate as run

    pairs = [tuple(x.split(":", 1)) for x in pair or []]
    run(models, reference=reference, mini=mini, b=bootstrap, extra_pairs=pairs, tag=tag)


@app.command("latency")
def latency(
    pages: Annotated[int, typer.Option(help="Test page variants timed.")] = 50,
    threads: Annotated[int, typer.Option(help="CPU cores (and threads) used.")] = 4,
    models: Annotated[list[str] | None, typer.Argument(help="Default: all detectors.")] = None,
) -> None:
    """CPU ms/block and ms/page of each detector -> results/tables/latency.csv."""
    from pageguard.eval.latency import measure

    measure(n_pages=pages, threads=threads, models=models)


@app.command("cascade")
def cascade(
    models: Annotated[list[str], typer.Argument(help="PageGuard models (block predictions).")],
) -> None:
    """TF-IDF prefilter -> PageGuard on each page's top-k blocks -> results/tables/cascade.csv."""
    from pageguard.eval.cascade import evaluate as run

    run(models)


@app.command("in-the-wild")
def in_the_wild(
    force_fetch: Annotated[bool, typer.Option(help="Fetch again even if cached.")] = False,
) -> None:
    """Real AI-directed pages (annotations/in_the_wild.yaml) -> results/tables/in_the_wild.csv."""
    from pageguard.eval.in_the_wild import evaluate as run

    run(force_fetch=force_fetch)


@app.command("benign-slice")
def benign_slice(
    models: Annotated[list[str], typer.Argument(help="Models with test_benign predictions.")],
) -> None:
    """False alarms caused by benign text inserted into clean test pages -> benign_slice.csv."""
    from pageguard.eval.benign_slice import evaluate as run

    run(models)


@app.command("shift")
def shift(
    models: Annotated[list[str], typer.Argument(help="Models with test predictions.")],
) -> None:
    """Generator shift on English injections, test vs training generator -> generator_shift.csv."""
    from pageguard.eval.shift import evaluate as run

    run(models)


@app.command("plots")
def plots() -> None:
    """Report figures from results/tables/ -> results/figures/."""
    from pageguard.eval.plots import make_all

    make_all()


@app.command("tables")
def tables() -> None:
    """Report tables (markdown) from results/tables/ -> results/tables/report/."""
    from pageguard.eval.tables import write_all

    write_all()


if __name__ == "__main__":
    app()
