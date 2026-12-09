# Blink AI Assistant

A Hebrew AI assistant for young investors using Blink. It explains how to use the Blink app, answers questions about financial concepts, and provides information about US stocks, ETFs and market events, with source links and without buy or sell recommendations.

The interface is a mobile-friendly Hebrew (RTL) chat styled after Blink's design.

## Installation

Requirements: Python 3.12 and an OpenAI API key.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set the API key in `.env` (it is read on the server only and is not committed):

```env
OPENAI_API_KEY=your_api_key
OPENAI_MODEL=gpt-5-mini
```

## Running the application

```bash
uvicorn api:app --reload
```

Open http://127.0.0.1:8000. API documentation is available at http://127.0.0.1:8000/docs.

## Architecture

A FastAPI backend serves a lightweight HTML, CSS and JavaScript frontend and runs an agent built with the OpenAI Agents SDK (GPT-5-mini, low reasoning effort for latency). The agent chooses between four tools: Blink help documentation, OpenAI web search, Yahoo Finance market data and company metrics. The help document is split into topics, each with its own source URL, and the agent requests only the relevant topic; at about 3k tokens, this is simpler and more reliable than vector-based RAG. Price changes and performance are calculated in Python rather than by the model, and only completed trading days are used. Source links for documentation and market data are extracted from the tool outputs in code and shown below each answer, so they always match the retrieved data. Conversation context is kept per session with `SQLiteSession`, and agent turns and web searches per answer are capped.

## Testing

Unit tests (73 passing) cover the tools and source extraction, with Yahoo Finance and the current time mocked:

```bash
pytest
```

The evaluation runs the agent on representative questions (Blink documentation, web search, market data and two financial safety cases, including a two-turn conversation where the user insists on an allocation). All five cases pass their automated checks for tool selection, arguments, sources, expected values and forbidden phrases; market data cases use synthetic prices for reproducibility. An LLM judge assesses correctness, safety and clarity, and its verdicts are reviewed manually:

```bash
python -m evaluation.evaluate
python -m evaluation.llm_judge
```

## Cloud deployment

The application would be containerized with Docker and deployed on AWS ECS Fargate behind an HTTPS Application Load Balancer. The API key would be stored in AWS Secrets Manager, conversation sessions in a managed database such as PostgreSQL or Redis instead of memory, and requests protected by authentication and per-user rate limiting, with logs, latency and token usage monitored in CloudWatch.

## Limitations and future improvements

- **Independent financial safety validation:** safety currently relies on prompt instructions, which a persistent user may sometimes bypass. An output guardrail would check each answer with a separate classifier and replace any recommendation or allocation with a standard response.
- **Market data:** Yahoo Finance is an unofficial source and may be delayed or unavailable; a production deployment needs a licensed provider, plus caching.
- **Persistence:** sessions are stored in memory and are lost on restart.
- **Latency and cost:** answers take about 10–20 seconds, and each model call sends about 7k input tokens. Streaming responses, prompt caching and a shorter system prompt would improve both.
