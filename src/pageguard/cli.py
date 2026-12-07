"""Command-line entry point: `pageguard <group> <command>`."""

from __future__ import annotations

import asyncio
import logging
from typing import Annotated

import typer

app = typer.Typer(no_args_is_help=True, add_completion=False)
llm_app = typer.Typer(no_args_is_help=True, help="LLM provider utilities.")
app.add_typer(llm_app, name="llm")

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


if __name__ == "__main__":
    app()
