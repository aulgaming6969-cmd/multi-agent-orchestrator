"""Task routing logic - routes subtasks to appropriate agents."""

from dataclasses import dataclass
from typing import Optional

from ..agents import AgentRole


@dataclass
class RoutingDecision:
    agent_role: AgentRole
    priority: int  # 1 = highest
    reason: str
    estimated_tokens: int


class TaskRouter:
    """Routes tasks to the most appropriate agent based on task analysis."""

    # Keywords that indicate which agent should handle the task
    ROUTING_RULES = {
        AgentRole.RESEARCH: [
            "analyze", "research", "investigate", "compare", "evaluate",
            "requirements", "architecture", "design", "plan", "explore",
            "trade-offs", "alternatives", "best practices",
        ],
        AgentRole.CODER: [
            "implement", "build", "create", "write", "code", "develop",
            "refactor", "fix", "add", "integrate", "migrate", "deploy",
            "function", "class", "module", "api", "endpoint",
        ],
        AgentRole.REVIEWER: [
            "review", "audit", "check", "verify", "validate", "test",
            "security", "performance", "quality", "bugs", "vulnerabilities",
        ],
    }

    # Token estimates per task type
    TOKEN_ESTIMATES = {
        AgentRole.RESEARCH: 3000,
        AgentRole.CODER: 6000,
        AgentRole.REVIEWER: 4000,
    }

    def route(self, task: str, available_agents: list[AgentRole]) -> list[RoutingDecision]:
        """Determine which agents should handle the task and in what order."""
        task_lower = task.lower()
        scores: dict[AgentRole, int] = {role: 0 for role in available_agents}

        for role, keywords in self.ROUTING_RULES.items():
            if role not in available_agents:
                continue
            for keyword in keywords:
                if keyword in task_lower:
                    scores[role] += 1

        # Default pipeline: research -> code -> review
        decisions = []
        sorted_roles = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        for priority, (role, score) in enumerate(sorted_roles, 1):
            if score > 0 or role in available_agents:
                decisions.append(RoutingDecision(
                    agent_role=role,
                    priority=priority,
                    reason=self._get_reason(role, score),
                    estimated_tokens=self.TOKEN_ESTIMATES.get(role, 4000),
                ))

        # If no clear routing, use default pipeline
        if not decisions:
            decisions = [
                RoutingDecision(AgentRole.RESEARCH, 1, "Default: analyze first", 3000),
                RoutingDecision(AgentRole.CODER, 2, "Default: implement", 6000),
                RoutingDecision(AgentRole.REVIEWER, 3, "Default: review output", 4000),
            ]

        return decisions

    def _get_reason(self, role: AgentRole, score: int) -> str:
        reasons = {
            AgentRole.RESEARCH: f"Task requires analysis/research (score: {score})",
            AgentRole.CODER: f"Task requires implementation (score: {score})",
            AgentRole.REVIEWER: f"Task requires review/validation (score: {score})",
        }
        return reasons.get(role, f"Matched with score: {score}")

    def estimate_total_tokens(self, decisions: list[RoutingDecision]) -> int:
        """Estimate total tokens needed for all routing decisions."""
        return sum(d.estimated_tokens for d in decisions)
