"""Tests for MATO orchestrator."""

import pytest
import pytest_asyncio
from unittest.mock import AsyncMock, patch, MagicMock

from mato import Orchestrator, Config
from mato.agents import AgentRole, AgentResult
from mato.agents.research import ResearchAgent
from mato.agents.coder import CoderAgent
from mato.agents.reviewer import ReviewerAgent
from mato.context import ContextStore
from mato.routing import TaskRouter
from mato.utils import TokenBudget, TokenUsage


class TestTokenBudget:
    def test_initial_state(self):
        budget = TokenBudget(max_tokens=1_000_000)
        assert budget.remaining == 1_000_000
        assert budget.used.total == 0
        assert budget.utilization == 0.0

    def test_record_usage(self):
        budget = TokenBudget(max_tokens=1_000_000)
        budget.record("test-agent", prompt_tokens=500, completion_tokens=300)
        assert budget.used.total == 800
        assert budget.remaining == 999_200

    def test_can_afford(self):
        budget = TokenBudget(max_tokens=1000)
        budget.record("agent", 400, 400)
        assert budget.can_afford(200) is True
        assert budget.can_afford(201) is False

    def test_utilization(self):
        budget = TokenBudget(max_tokens=10000)
        budget.record("agent", 2500, 2500)
        assert budget.utilization == 50.0

    def test_get_summary(self):
        budget = TokenBudget(max_tokens=1_000_000)
        budget.record("research", 1000, 500, "analyze task")
        budget.record("coder", 2000, 1500, "write code")
        summary = budget.get_summary()
        assert summary["total_used"] == 5000
        assert summary["by_agent"]["research"] == 1500
        assert summary["by_agent"]["coder"] == 3500
        assert summary["num_calls"] == 2


class TestContextStore:
    def test_put_and_get(self):
        store = ContextStore()
        store.put("key1", "value1", "agent-a")
        assert store.get("key1") == "value1"

    def test_get_nonexistent(self):
        store = ContextStore()
        assert store.get("missing") is None

    def test_get_by_agent(self):
        store = ContextStore()
        store.put("k1", "v1", "agent-a")
        store.put("k2", "v2", "agent-b")
        store.put("k3", "v3", "agent-a")
        results = store.get_by_agent("agent-a")
        assert results == {"k1": "v1", "k3": "v3"}

    def test_max_entries_eviction(self):
        store = ContextStore(max_entries=3)
        store.put("k1", "v1", "a")
        store.put("k2", "v2", "a")
        store.put("k3", "v3", "a")
        store.put("k4", "v4", "a")  # Should evict k1
        assert store.get("k1") is None
        assert store.get("k4") == "v4"
        assert store.size == 3

    def test_history(self):
        store = ContextStore()
        store.put("k1", "v1", "a")
        store.put("k2", "v2", "b")
        history = store.get_history()
        assert len(history) == 2
        assert history[0].key == "k1"


class TestTaskRouter:
    def test_route_research_task(self):
        router = TaskRouter()
        decisions = router.route(
            "analyze the requirements for a new auth system",
            [AgentRole.RESEARCH, AgentRole.CODER, AgentRole.REVIEWER]
        )
        assert decisions[0].agent_role == AgentRole.RESEARCH

    def test_route_coding_task(self):
        router = TaskRouter()
        decisions = router.route(
            "implement a REST API endpoint for user registration",
            [AgentRole.RESEARCH, AgentRole.CODER, AgentRole.REVIEWER]
        )
        assert decisions[0].agent_role == AgentRole.CODER

    def test_route_review_task(self):
        router = TaskRouter()
        decisions = router.route(
            "review the code for security vulnerabilities",
            [AgentRole.RESEARCH, AgentRole.CODER, AgentRole.REVIEWER]
        )
        assert decisions[0].agent_role == AgentRole.REVIEWER

    def test_estimate_tokens(self):
        router = TaskRouter()
        decisions = router.route(
            "build a caching layer",
            [AgentRole.RESEARCH, AgentRole.CODER, AgentRole.REVIEWER]
        )
        total = router.estimate_total_tokens(decisions)
        assert total > 0


class TestConfig:
    def test_default_config(self):
        config = Config()
        assert config.orchestrator_model == "MiMo-Reasoning-R1"
        assert config.max_concurrent_agents == 5
        assert "research" in config.agents
        assert "coder" in config.agents

    def test_load_nonexistent(self):
        config = Config.load("/nonexistent/path.yaml")
        assert config.orchestrator_model == "MiMo-Reasoning-R1"


@pytest.mark.asyncio
class TestOrchestrator:
    async def test_create_agent(self):
        orch = Orchestrator(api_key="test", base_url="http://localhost")
        agent = orch._create_agent("research")
        assert isinstance(agent, ResearchAgent)

    async def test_unknown_agent_raises(self):
        orch = Orchestrator(api_key="test", base_url="http://localhost")
        with pytest.raises(ValueError):
            orch._create_agent("nonexistent")

    async def test_register_custom_agent(self):
        orch = Orchestrator(api_key="test", base_url="http://localhost")

        class CustomAgent(ResearchAgent):
            name = "custom-agent"

        custom = CustomAgent(api_key="test", base_url="http://localhost")
        orch.register_agent(custom)
        retrieved = orch._create_agent("custom-agent")
        assert retrieved.name == "custom-agent"

    @patch("mato.agents.research.ResearchAgent.execute")
    @patch("mato.agents.coder.CoderAgent.execute")
    @patch("mato.agents.reviewer.ReviewerAgent.execute")
    async def test_full_pipeline(self, mock_reviewer, mock_coder, mock_research):
        mock_research.return_value = AgentResult(
            content="Research findings...", agent_name="research-agent",
            role=AgentRole.RESEARCH, tokens_used=1000
        )
        mock_coder.return_value = AgentResult(
            content="def hello(): pass", agent_name="coder-agent",
            role=AgentRole.CODER, tokens_used=2000
        )
        mock_reviewer.return_value = AgentResult(
            content="APPROVE - code looks good", agent_name="reviewer-agent",
            role=AgentRole.REVIEWER, tokens_used=1500,
            metadata={"needs_changes": False}
        )

        orch = Orchestrator(api_key="test", base_url="http://localhost")
        result = await orch.run("build a hello world function")

        assert result.agent_calls == 3
        assert "Research findings" in result.summary
        assert "def hello" in result.summary
