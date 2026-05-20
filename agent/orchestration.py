import os
import logging
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from tools.kirag_tool import retrieve_documents, RetrievedDocument
from tools.llm_tool import generate_answer, DocumentInput

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

TOPK_DOCS = int(os.getenv("TOPK_DOCS", "5"))

app = FastAPI()

# ----------------------------------------
# SCHEMAS
# ----------------------------------------

class ChatMessage(BaseModel):
    role: str   # "user" or "assistant"
    content: str

class AgentRequest(BaseModel):
    question: str
    num_beams: int = 2
    max_tokens: int = 512
    topk: int = TOPK_DOCS

class AgentResponse(BaseModel):
    question: str
    answer: str
    sources: list[RetrievedDocument]
    reasoning_chains: list
    model: str

# ----------------------------------------
# HEALTH
# ----------------------------------------

@app.get("/health")
def health():
    return {"status": "ok"}

# ----------------------------------------
# MAIN PIPELINE ENDPOINT
# ----------------------------------------

@app.post("/chat", response_model=AgentResponse)
async def chat(req: AgentRequest):
    """
    Full pipeline:
        1. KiRAG retrieves relevant documents
        2. Top-k documents passed to LLM
        3. LLM generates grounded answer
    """
    # ── Step 1: Retrieve ──
    logger.info(f"[RETRIEVE] question: {req.question}")
    try:
        kirag_result = await retrieve_documents(
            question=req.question,
            num_beams=req.num_beams
        )
    except Exception as e:
        logger.error(f"[RETRIEVE] failed: {e}")
        raise HTTPException(status_code=502, detail=f"KiRAG retrieval failed: {e}")

    logger.info(f"[RETRIEVE] got {len(kirag_result.retrieved_documents)} documents")

    # ── Step 2: Truncate to topk ──
    top_docs = kirag_result.retrieved_documents[:req.topk]

    # ── Step 3: Generate answer ──
    logger.info(f"[LLM] sending {len(top_docs)} docs to LLM")
    try:
        llm_result = await generate_answer(
            question=req.question,
            documents=[
                DocumentInput(
                    title=doc.title,
                    text=doc.text,
                    score=doc.score
                )
                for doc in top_docs
            ],
            reasoning_chains=kirag_result.reasoning_chains,
            max_tokens=req.max_tokens
        )
    except Exception as e:
        logger.error(f"[LLM] failed: {e}")
        raise HTTPException(status_code=502, detail=f"LLM service failed: {e}")

    logger.info(f"[LLM] answer generated")

    return AgentResponse(
        question=req.question,
        answer=llm_result.answer,
        sources=top_docs,
        reasoning_chains=kirag_result.reasoning_chains,
        model=llm_result.model
    )


# ----------------------------------------
# OPENWEBUI COMPATIBLE ENDPOINT
# OpenWebUI expects /v1/chat/completions
# in OpenAI format
# ----------------------------------------

class OpenAIMessage(BaseModel):
    role: str
    content: str

class OpenAIRequest(BaseModel):
    model: str = "kirag"
    messages: list[OpenAIMessage]
    max_tokens: int = 512

class OpenAIChoice(BaseModel):
    index: int
    message: OpenAIMessage
    finish_reason: str = "stop"

class OpenAIResponse(BaseModel):
    id: str = "kirag-response"
    object: str = "chat.completion"
    model: str
    choices: list[OpenAIChoice]

@app.post("/v1/chat/completions", response_model=OpenAIResponse)
async def openai_compat(req: OpenAIRequest):
    """
    OpenAI-compatible endpoint so OpenWebUI can talk
    to this agent directly as a custom model.
    Extracts the last user message as the question.
    """
    # extract last user message
    user_messages = [m for m in req.messages if m.role == "user"]
    if not user_messages:
        raise HTTPException(status_code=400, detail="No user message found")

    question = user_messages[-1].content

    # run pipeline
    agent_req = AgentRequest(
        question=question,
        max_tokens=req.max_tokens
    )
    result = await chat(agent_req)

    # format sources as footnotes
    sources_text = "\n\n---\n**Sources:**\n" + "\n".join(
        f"[{i+1}] {doc.title} (score: {doc.score:.3f})"
        for i, doc in enumerate(result.sources)
    )

    return OpenAIResponse(
        model=req.model,
        choices=[
            OpenAIChoice(
                index=0,
                message=OpenAIMessage(
                    role="assistant",
                    content=result.answer + sources_text
                )
            )
        ]
    )