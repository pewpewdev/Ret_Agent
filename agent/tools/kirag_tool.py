import httpx
from pydantic import BaseModel

KIRAG_URL = "http://kirag:8000"

class RetrievedDocument(BaseModel):
    id: str
    title: str
    text: str
    score: float

class KiRAGResponse(BaseModel):
    question: str
    reasoning_chains: list
    retrieved_documents: list[RetrievedDocument]

async def retrieve_documents(question: str, num_beams: int = 2) -> KiRAGResponse:
    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(
            f"{KIRAG_URL}/retrieve",
            json={"question": question, "num_beams": num_beams}
        )
        response.raise_for_status()
        return KiRAGResponse(**response.json())