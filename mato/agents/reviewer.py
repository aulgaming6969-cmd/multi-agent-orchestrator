"""Reviewer agent - reviews code and provides feedback."""

from typing import Optional

from . import BaseAgent, AgentRole, AgentResult


class ReviewerAgent(BaseAgent):
    role = AgentRole.REVIEWER
    name = "reviewer-agent"
    system_prompt = """You are a senior code reviewer with expertise in software quality, security, and performance.
Your job is to:
1. Review code for correctness, security, and performance
2. Identify bugs, vulnerabilities, and anti-patterns
3. Suggest improvements and optimizations
4. Verify adherence to best practices
5. Check for edge cases and error handling gaps

Provide actionable feedback with specific line references and suggested fixes.
Rate the code: APPROVE, REQUEST_CHANGES, or NEEDS_DISCUSSION."""

    async def execute(self, task: str, context: Optional[dict] = None) -> AgentResult:
        context_str = None
        if context:
            parts = []
            if context.get("code"):
                parts.append(f"Code to Review:\n```\n{context['code']}\n```")
            if context.get("research"):
                parts.append(f"Original Requirements:\n{context['research']}")
            context_str = "\n\n---\n\n".join(parts) if parts else None

        prompt = f"""Review the code provided in context for the following task:

Task: {task}

Evaluate:
1. Correctness - Does it solve the task correctly?
2. Security - Any vulnerabilities or unsafe patterns?
3. Performance - Any bottlenecks or inefficiencies?
4. Maintainability - Is it readable and well-structured?
5. Edge Cases - Are error scenarios handled?

Provide:
- Overall verdict: APPROVE / REQUEST_CHANGES / NEEDS_DISCUSSION
- Specific issues with line references
- Suggested improvements
- Security findings (if any)"""

        result = await self.reason(prompt, chain_of_thought=True, context=context_str)

        # Determine if changes are needed
        needs_changes = "REQUEST_CHANGES" in result.upper()

        return AgentResult(
            content=result,
            agent_name=self.name,
            role=self.role,
            tokens_used=self.total_tokens_used,
            reasoning_steps=["analyze_correctness", "check_security", "evaluate_performance", "verdict"],
            metadata={"needs_changes": needs_changes},
        )
