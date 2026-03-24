"""PaperPilot CLI — run from the project root."""

from __future__ import annotations

import asyncio
import sys
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt

from paper_pilot.agents.orchestrator import run_research, run_followup

console = Console()


def banner() -> None:
    console.print(
        Panel.fit(
            "[bold cyan]PaperPilot[/bold cyan]  [dim]Multi-Agent Research Assistant[/dim]\n"
            "[dim]Powered by OpenAI Agents SDK[/dim]",
            border_style="cyan",
        )
    )


async def main() -> None:
    banner()

    # Get topic from CLI arg or prompt
    if len(sys.argv) > 1:
        topic = " ".join(sys.argv[1:])
        console.print(f"[bold]Topic:[/bold] {topic}\n")
    else:
        topic = Prompt.ask("[bold cyan]Enter research topic[/bold cyan]")

    console.print("\n[yellow]Starting research pipeline...[/yellow]\n")

    try:
        report, session_id = await run_research(topic)
    except Exception as e:
        console.print(f"[red]Error during research: {e}[/red]")
        raise

    console.print("\n")
    console.print(Markdown(report))
    console.print(f"\n[dim]Session ID: {session_id}[/dim]\n")

    # Follow-up Q&A loop
    console.print("[dim]Ask follow-up questions, or press Enter to exit.[/dim]")
    while True:
        question = Prompt.ask("\n[bold cyan]Question[/bold cyan]", default="")
        if not question.strip():
            break
        console.print("\n[yellow]Thinking...[/yellow]")
        try:
            answer = await run_followup(question, session_id)
            console.print("\n")
            console.print(Markdown(answer))
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")

    console.print("\n[dim]Goodbye![/dim]")


if __name__ == "__main__":
    asyncio.run(main())
