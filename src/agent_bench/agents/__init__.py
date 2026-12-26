"""Single-agent (ReAct) and multi-agent (LangGraph) implementations."""

from agent_bench.agents.multi_agent import run_multi_agent
from agent_bench.agents.single_agent import run_single_agent

__all__ = ["run_single_agent", "run_multi_agent"]
