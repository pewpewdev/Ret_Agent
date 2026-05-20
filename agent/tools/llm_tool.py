import httpx
from pydantic import BaseModel

LLM_URL = "http://llm-service:8001"

class DocumentInput(BaseModel):
    title: str
    text: str
    score: float = 0.0

class LLMResponse(BaseModel):
    question: str
    answer: str
    model: str

async def generate_answer(
    question: str,
    documents: list[DocumentInput],
    reasoning_chains: list = [],
    max_tokens: int = 512
) -> LLMResponse:
    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(
            f"{LLM_URL}/answer",
            json={
                "question": question,
                "documents": [doc.model_dump() for doc in documents],
                "reasoning_chains": reasoning_chains,
                "max_tokens": max_tokens
            }
        )
        response.raise_for_status()
        return LLMResponse(**response.json())