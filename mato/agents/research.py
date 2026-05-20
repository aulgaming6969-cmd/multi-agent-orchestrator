"""Research agent - gathers information and analyzes requirements."""

from typing import Optional

from . import BaseAgent, AgentRole, AgentResult


class ResearchAgent(BaseAgent):
    role = AgentRole.RESEARCH
    name = "research-agent"
    system_prompt = """You are a senior software architect and research specialist.
Your job is to:
1. Analyze task requirements thoroughly
2. Identify potential approaches and trade-offs
3. Research best practices and patterns
4. Provide structured findings for other agents

Output format:
- Requirements Analysis
- Recommended Approach
- Key Considerations
- Potential Risks
- Dependencies & Prerequisites"""

    async def execute(self, task: str, context: Optional[dict] = None) -> AgentResult:
        context_str = None
        if context and context.get("previous_findings"):
            context_str = "\n".join(
                f"[{k}]: {v}" for k, v in context["previous_findings"].items()
            )

        prompt = f"""Analyze the following task and provide structured research findings:

Task: {task}

Provide:
1. Requirements breakdown
2. Recommended technical approach
3. Architecture considerations
4. Potential challenges and mitigations
5. Estimated complexity (tokens/compute needed)"""

        result = await self.reason(prompt, chain_of_thought=True, context=context_str)

        return AgentResult(
            content=result,
            agent_name=self.name,
            role=self.role,
            tokens_used=self.total_tokens_used,
            reasoning_steps=["analyze_requirements", "research_patterns", "synthesize_findings"],
        )
