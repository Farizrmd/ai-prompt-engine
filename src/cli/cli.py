"""CLI tool for prompt engineering operations."""

import asyncio
import json
import uuid
from datetime import datetime, timezone

import click
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.syntax import Syntax

from ..database import init_db, SessionLocal, Prompt, PromptVersion
from ..templates.engine import PromptTemplate, execute_prompt, PromptChain

console = Console()


@click.group()
def cli():
    """AI Prompt Engine - Prompt engineering toolkit."""
    pass


@cli.command()
@click.option("--name", "-n", required=True, help="Prompt name")
@click.option("--template", "-t", required=True, help="Prompt template (Jinja2)")
@click.option("--system", "-s", default="", help="System message")
@click.option("--category", "-c", default="general", help="Category")
@click.option("--tags", multiple=True, help="Tags (repeatable)")
def create(name: str, template: str, system: str, category: str, tags: tuple):
    """Create a new prompt template."""
    init_db()
    db = SessionLocal()

    prompt_id = str(uuid.uuid4())
    version_id = str(uuid.uuid4())

    prompt_obj = PromptTemplate(template=template, system_message=system)

    prompt = Prompt(
        id=prompt_id,
        name=name,
        category=category,
        tags=list(tags),
    )
    db.add(prompt)

    version = PromptVersion(
        id=version_id,
        prompt_id=prompt_id,
        version=1,
        template=template,
        variables=prompt_obj.variables,
        system_message=system,
        is_active=True,
    )
    db.add(version)
    db.commit()

    console.print(Panel(
        f"[green]Created prompt:[/green] {name}\n"
        f"[dim]ID:[/dim] {prompt_id}\n"
        f"[dim]Variables:[/dim] {', '.join(prompt_obj.variables)}",
        title="✅ Success",
    ))


@cli.command()
@click.argument("prompt_id")
@click.option("--var", "-v", multiple=True, help="Variable in key=value format")
def render(prompt_id: str, var: tuple):
    """Render a prompt template with variables."""
    init_db()
    db = SessionLocal()

    version = (
        db.query(PromptVersion)
        .filter(PromptVersion.prompt_id == prompt_id, PromptVersion.is_active == True)
        .first()
    )
    if not version:
        console.print(f"[red]No active version found for prompt {prompt_id}[/red]")
        return

    variables = {}
    for v in var:
        key, _, value = v.partition("=")
        variables[key.strip()] = value.strip()

    template = PromptTemplate(template=version.template, system_message=version.system_message)
    try:
        rendered = template.render(**variables)
        system = template.render_system(**variables)

        if system:
            console.print(Panel(system, title="🔧 System Message", border_style="blue"))
        console.print(Panel(rendered, title="📝 Rendered Prompt", border_style="green"))
    except ValueError as e:
        console.print(f"[red]Error:[/red] {e}")


@cli.command()
@click.argument("prompt_id")
@click.option("--var", "-v", multiple=True, help="Variable in key=value format")
def run(prompt_id: str, var: tuple):
    """Execute a prompt and get AI response."""
    init_db()
    db = SessionLocal()

    version = (
        db.query(PromptVersion)
        .filter(PromptVersion.prompt_id == prompt_id, PromptVersion.is_active == True)
        .first()
    )
    if not version:
        console.print(f"[red]No active version found for prompt {prompt_id}[/red]")
        return

    variables = {}
    for v in var:
        key, _, value = v.partition("=")
        variables[key.strip()] = value.strip()

    template = PromptTemplate(template=version.template, system_message=version.system_message)
    rendered = template.render(**variables)
    system = template.render_system(**variables)

    console.print("[dim]Executing prompt...[/dim]")
    result = asyncio.run(execute_prompt(
        prompt=rendered,
        system_message=system,
        model=version.model or "",
        temperature=version.temperature,
        max_tokens=version.max_tokens,
    ))

    console.print(Panel(result, title="🤖 AI Response", border_style="cyan"))


@cli.command("list")
@click.option("--category", "-c", help="Filter by category")
def list_prompts(category: str):
    """List all prompt templates."""
    init_db()
    db = SessionLocal()

    query = db.query(Prompt)
    if category:
        query = query.filter(Prompt.category == category)

    prompts = query.all()

    if not prompts:
        console.print("[dim]No prompts found.[/dim]")
        return

    table = Table(title="📋 Prompts")
    table.add_column("ID", style="dim", max_width=8)
    table.add_column("Name", style="bold")
    table.add_column("Category")
    table.add_column("Tags")
    table.add_column("Versions", justify="center")
    table.add_column("Created")

    for p in prompts:
        versions = db.query(PromptVersion).filter(PromptVersion.prompt_id == p.id).count()
        table.add_row(
            p.id[:8],
            p.name,
            p.category,
            ", ".join(p.tags or []),
            str(versions),
            p.created_at.strftime("%Y-%m-%d") if p.created_at else "",
        )

    console.print(table)


@cli.command()
@click.argument("prompt_id")
def versions(prompt_id: str):
    """List versions for a prompt."""
    init_db()
    db = SessionLocal()

    vers = (
        db.query(PromptVersion)
        .filter(PromptVersion.prompt_id == prompt_id)
        .order_by(PromptVersion.version.desc())
        .all()
    )

    if not vers:
        console.print(f"[dim]No versions found for {prompt_id}[/dim]")
        return

    table = Table(title=f"📦 Versions for {prompt_id[:8]}")
    table.add_column("Version", justify="center")
    table.add_column("Active", justify="center")
    table.add_column("Variables")
    table.add_column("Template (preview)")
    table.add_column("Created")

    for v in vers:
        preview = v.template[:80] + "..." if len(v.template) > 80 else v.template
        table.add_row(
            str(v.version),
            "✅" if v.is_active else "❌",
            ", ".join(v.variables or []),
            preview,
            v.created_at.strftime("%Y-%m-%d %H:%M") if v.created_at else "",
        )

    console.print(table)


@cli.command()
@click.argument("prompt_id")
@click.option("--template", "-t", required=True, help="New template")
@click.option("--system", "-s", default="", help="System message")
@click.option("--notes", "-n", default="", help="Version notes")
def update(prompt_id: str, template: str, system: str, notes: str):
    """Add a new version to an existing prompt."""
    init_db()
    db = SessionLocal()

    # Get latest version number
    latest = (
        db.query(PromptVersion)
        .filter(PromptVersion.prompt_id == prompt_id)
        .order_by(PromptVersion.version.desc())
        .first()
    )
    if not latest:
        console.print(f"[red]Prompt {prompt_id} not found[/red]")
        return

    # Deactivate old version
    latest.is_active = False

    prompt_obj = PromptTemplate(template=template, system_message=system)

    new_version = PromptVersion(
        id=str(uuid.uuid4()),
        prompt_id=prompt_id,
        version=latest.version + 1,
        template=template,
        variables=prompt_obj.variables,
        system_message=system,
        notes=notes,
        is_active=True,
    )
    db.add(new_version)
    db.commit()

    console.print(Panel(
        f"[green]Created version {new_version.version}[/green]\n"
        f"[dim]Variables:[/dim] {', '.join(prompt_obj.variables)}",
        title="✅ Updated",
    ))


if __name__ == "__main__":
    cli()
