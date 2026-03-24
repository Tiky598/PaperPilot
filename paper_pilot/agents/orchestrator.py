"""Orchestrator: coordinates the multi-agent research pipeline."""

from __future__ import annotations

import uuid
from agents import Agent, Runner, handoff

from paper_pilot.prompts.templates import ORCHESTRATOR
from paper_pilot.agents.search import build_search_agent
from paper_pilot.agents.reader import build_reader_agent, set_session as reader_set_session
from paper_pilot.agents.analyst import build_analyst_agent, set_session as analyst_set_session
from paper_pilot.agents.writer import build_writer_agent, set_session as writer_set_session
from paper_pilot import config


def build_pipeline(session_id: str | None = None) -> tuple[Agent, str]:
    """Build the full multi-agent pipeline.

    Returns (orchestrator_agent, session_id).
    """
    sid = session_id or uuid.uuid4().hex[:8]

    # Configure session for stateful agents
    reader_set_session(sid)
    analyst_set_session(sid)
    writer_set_session(sid)

    search_agent = build_search_agent()
    reader_agent = build_reader_agent()
    analyst_agent = build_analyst_agent()
    writer_agent = build_writer_agent()

    orchestrator = Agent(
        name="Orchestrator",
        instructions=ORCHESTRATOR,
        handoffs=[
            handoff(search_agent),
            handoff(reader_agent),
            handoff(analyst_agent),
            handoff(writer_agent),
        ],
        model=config.MAIN_MODEL,
    )

    return orchestrator, sid


async def run_research(topic: str, session_id: str | None = None) -> tuple[str, str]:
    """Run the full autonomous research pipeline for a given topic.

    Returns (final_output, session_id).
    """
    orchestrator, sid = build_pipeline(session_id)

    result = await Runner.run(
        orchestrator,
        input=f"Please research the following topic: {topic}",
    )

    return result.final_output, sid


async def run_followup(question: str, session_id: str) -> str:
    """Run a follow-up Q&A on an existing research session."""
    orchestrator, _ = build_pipeline(session_id)

    result = await Runner.run(
        orchestrator,
        input=question,
    )
    return result.final_output
