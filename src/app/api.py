from fastapi import FastAPI
from pydantic import BaseModel

from src.training.chat_llama import chat_once

app = FastAPI(title="legal-llm API", version="0.1.0")


class ChatRequest(BaseModel):
    prompt: str


class ChatResponse(BaseModel):
    reply: str


@app.get("/")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    reply = chat_once(request.prompt)
    return ChatResponse(reply=reply)
