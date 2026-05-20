"""Coder agent - generates code based on research findings."""

from typing import Optional

from . import BaseAgent, AgentRole, AgentResult


class CoderAgent(BaseAgent):
    role = AgentRole.CODER
    name = "coder-agent"
    system_prompt = """You are an expert software engineer specializing in writing clean, production-ready code.
Your job is to:
1. Implement solutions based on research findings and task requirements
2. Write well-structured, documented code
3. Include error handling and edge cases
4. Follow best practices for the language/framework
5. Add inline comments for complex logic

Always produce complete, runnable code. Never use placeholders or TODOs in critical paths."""

    async def execute(self, task: str, context: Optional[dict] = None) -> AgentResult:
        context_str = None
        if context:
            parts = []
            if context.get("research"):
                parts.append(f"Research Findings:\n{context['research']}")
            if context.get("review_feedback"):
                parts.append(f"Review Feedback:\n{context['review_feedback']}")
            if context.get("existing_code"):
                parts.append(f"Existing Code:\n{context['existing_code']}")
            context_str = "\n\n---\n\n".join(parts) if parts else None

        prompt = f"""Implement the following task. Write complete, production-ready code.

Task: {task}

Requirements:
- Clean, readable code with proper documentation
- Comprehensive error handling
- Type hints where applicable
- Follow SOLID principles
- Include necessary imports"""

        result = await self.reason(prompt, chain_of_thought=True, context=context_str)

        return AgentResult(
            content=result,
            agent_name=self.name,
            role=self.role,
            tokens_used=self.total_tokens_used,
            reasoning_steps=["plan_implementation", "write_code", "add_error_handling", "document"],
        )
