# Blink AI Assistant

A Hebrew-language AI assistant designed primarily for young investors beginning their investment journey. The assistant provides guidance on using Blink, explains financial concepts, and retrieves current market information and historical stock and ETF performance.

## Features

- Mobile-responsive Hebrew RTL chat interface.
- Blink-specific answers grounded in supplied help documentation.
- Web search for current financial information.
- Stock and ETF market data retrieval using Yahoo Finance.
- Deterministic calculation of price changes and performance metrics.
- Multi-turn conversation memory.
- Source links, price currencies and observation dates.
- Educational financial explanations without personalized investment recommendations.

## Architecture

The application uses a FastAPI backend, the OpenAI Agents SDK with GPT-5-mini, and a lightweight HTML, CSS and JavaScript frontend.

The agent dynamically selects the appropriate tools according to the user's question:

- **Documentation retrieval:** Retrieves the supplied Blink help documentation.
- **Web search:** Retrieves current external information.
- **Market data:** Retrieves historical prices and calculates performance metrics.
- **Company metrics:** Retrieves financial fundamentals.

Conversation context is maintained using SQLiteSession.

The supplied Blink documentation is sufficiently small to retrieve in full when relevant. This avoids introducing unnecessary vector database infrastructure for the current scope.

Financial calculations are performed deterministically in Python rather than relying on the language model.

## Installation and Running

Requirements: Python 3.12 and an OpenAI API key.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create the environment configuration:

```bash
cp .env.example .env
```

Set the OpenAI API key in `.env`:

```env
OPENAI_API_KEY=your_api_key
OPENAI_MODEL=gpt-5-mini
```

Start the application:

```bash
uvicorn api:app --reload
```

Open the application at:

http://127.0.0.1:8000

Interactive API documentation is available at:

http://127.0.0.1:8000/docs

## Testing

Run the unit tests:

```bash
pytest
```

## Performance Optimization

Initial latency measurements showed an average agent execution time of approximately 23.54 seconds across the three required demo scenarios.

Configuring GPT-5-mini with low reasoning effort reduced the observed average latency to 14.24 seconds.

| Scenario | Baseline | Low reasoning effort |
|---|---:|---:|
| Blink documentation | 22.92s | 17.32s |
| Web search | 25.76s | 13.28s |
| Market data comparison | 21.93s | 12.13s |
| Average | 23.54s | 14.24s |

This represents an observed latency reduction of approximately 39.5%.

These are preliminary measurements based on one execution per scenario per configuration.

## Security and Limitations

- API credentials are stored in environment variables and are not exposed to the frontend.
- LLM responses are treated as untrusted content and rendered without injecting arbitrary HTML.
- Agent execution turns and hosted tool calls are limited.
- Conversation sessions are currently stored in memory and are lost when the application restarts.
- Yahoo Finance is an unofficial market data integration and may return delayed, incomplete or unavailable data.
- The assistant does not access trading accounts or execute transactions.

## Cloud Deployment

For production deployment, the application could be containerized using Docker and deployed on AWS ECS Fargate behind an HTTPS Application Load Balancer. API credentials would be managed through AWS Secrets Manager, with persistent conversation storage, authentication, rate limiting and centralized monitoring through CloudWatch.

## Future Improvements

- Streaming responses to improve perceived responsiveness.
- Market data caching and parallel retrieval.
- Persistent conversation storage.
- Production-grade market data provider integration.
- Expanded automated evaluation and monitoring.
- Semantic document retrieval as the knowledge base grows.