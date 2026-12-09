import logging
from uuid import uuid4

from agents import Runner, SQLiteSession
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from blink_ai_assistant import blink_agent, MAX_TURNS


logger = logging.getLogger(__name__)

app = FastAPI(
    title="Blink AI Assistant",
    version="1.0.0"
)

sessions: dict[str, SQLiteSession] = {}


class SessionResponse(BaseModel):
    session_id: str


class ChatRequest(BaseModel):
    session_id: str
    message: str = Field(min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    session_id: str
    answer: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/sessions", response_model=SessionResponse)
def create_session():
    session_id = str(uuid4())
    sessions[session_id] = SQLiteSession(session_id)

    return SessionResponse(session_id=session_id)


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    message = request.message.strip()

    if not message:
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty"
        )

    session = sessions.get(request.session_id)

    if session is None:
        raise HTTPException(
            status_code=404,
            detail="Session not found"
        )

    try:
        result = await Runner.run(
            blink_agent,
            message,
            session=session,
            max_turns=MAX_TURNS
        )

    except Exception:
        logger.exception("Agent execution failed")

        raise HTTPException(
            status_code=502,
            detail="Unable to generate an answer"
        )

    return ChatResponse(
        session_id=request.session_id,
        answer=result.final_output
    )