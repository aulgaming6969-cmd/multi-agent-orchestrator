# Multi-Agent Task Orchestrator (MATO)

A Python framework for orchestrating multiple AI agents that collaborate to solve complex tasks through decomposition, delegation, and synthesis.

## Architecture

```
┌─────────────────────────────────────────────┐
│              Orchestrator Agent              │
│  (Task Decomposition & Result Synthesis)    │
└──────────┬──────────┬──────────┬────────────┘
           │          │          │
    ┌──────▼──┐ ┌─────▼───┐ ┌───▼──────┐
    │ Research │ │  Coder  │ │ Reviewer │
    │  Agent   │ │  Agent  │ │  Agent   │
    └──────────┘ └─────────┘ └──────────┘
           │          │          │
    ┌──────▼──────────▼──────────▼────────┐
    │         Shared Context Store         │
    └──────────────────────────────────────┘
```

## Features

- **Task Decomposition** — Automatically breaks complex tasks into subtasks
- **Multi-Agent Collaboration** — Specialized agents (research, coding, review) work in parallel
- **Chain-of-Thought Reasoning** — Long-chain reasoning with step verification
- **Context Sharing** — Agents share findings through a unified context store
- **Adaptive Routing** — Routes subtasks to the most capable agent
- **Token Budget Management** — Tracks and optimizes token usage across agents
- **Retry & Fallback** — Automatic retry with exponential backoff and model fallback
- **Streaming Output** — Real-time progress streaming via SSE

## Quick Start

```bash
pip install -r requirements.txt

# Set your API key
export MIMO_API_KEY="your-key-here"
export MIMO_BASE_URL="https://platform.xiaomimimo.com/v1"

# Run the orchestrator
python -m mato "Refactor the authentication module to use JWT tokens"
```

## Usage

### CLI

```bash
# Simple task
python -m mato "Build a REST API for user management with CRUD operations"

# With specific agents
python -m mato --agents research,coder,reviewer "Implement rate limiting middleware"

# With token budget
python -m mato --max-tokens 5000000 "Design and implement a caching layer"
```

### Python API

```python
from mato import Orchestrator, AgentConfig

orchestrator = Orchestrator(
    api_key="your-mimo-key",
    base_url="https://platform.xiaomimimo.com/v1",
    model="MiMo-Reasoning-R1",
)

# Define task
result = await orchestrator.run(
    task="Build a WebSocket chat server with authentication",
    agents=["research", "coder", "reviewer"],
    max_tokens=2_000_000,
)

print(result.summary)
print(f"Tokens used: {result.token_usage.total}")
```

### Custom Agents

```python
from mato import BaseAgent, AgentRole

class SecurityAgent(BaseAgent):
    role = AgentRole.SPECIALIST
    name = "security-auditor"
    system_prompt = "You are a security expert. Analyze code for vulnerabilities."

    async def execute(self, task, context):
        # Agent logic here
        findings = await self.reason(task, chain_of_thought=True)
        return findings

# Register and use
orchestrator.register_agent(SecurityAgent())
```

## Configuration

```yaml
# mato.yaml
orchestrator:
  model: MiMo-Reasoning-R1
  max_concurrent_agents: 5
  token_budget: 10_000_000
  timeout: 300

agents:
  research:
    model: MiMo-V2.5-32B
    temperature: 0.3
    max_tokens: 4096
  coder:
    model: MiMo-Reasoning-R1
    temperature: 0.1
    max_tokens: 8192
  reviewer:
    model: MiMo-V2.5-32B
    temperature: 0.2
    max_tokens: 4096

context_store:
  backend: memory  # or redis, sqlite
  max_entries: 1000

retry:
  max_attempts: 3
  backoff_factor: 2
  fallback_model: MiMo-V2.5-32B
```

## Project Structure

```
mato/
├── __init__.py
├── __main__.py
├── orchestrator.py      # Main orchestrator logic
├── agents/
│   ├── __init__.py
│   ├── base.py          # Base agent class
│   ├── research.py      # Research agent
│   ├── coder.py         # Coding agent
│   └── reviewer.py      # Code review agent
├── context/
│   ├── __init__.py
│   └── store.py         # Shared context store
├── routing/
│   ├── __init__.py
│   └── router.py        # Task routing logic
├── utils/
│   ├── __init__.py
│   ├── tokens.py        # Token budget tracking
│   └── streaming.py     # SSE streaming
└── config.py            # Configuration management
```

## Token Usage

MATO tracks token consumption across all agents:

```python
result = await orchestrator.run(task="...")
print(result.token_usage)
# TokenUsage(prompt=125000, completion=45000, total=170000, cost_estimate=0.0)
```

## License

MIT
