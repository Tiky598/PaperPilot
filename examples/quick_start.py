"""Quick start demo — run without any arguments."""

from __future__ import annotations

import asyncio
from paper_pilot.agents.orchestrator import run_research

DEMO_TOPIC = "vision-language models for robotic manipulation"


async def main():
    print(f"[PaperPilot Demo] Researching: {DEMO_TOPIC}\n")
    print("=" * 60)
    report, session_id = await run_research(DEMO_TOPIC)
    print(report)
    print(f"\n[Session ID: {session_id}]")


if __name__ == "__main__":
    asyncio.run(main())
