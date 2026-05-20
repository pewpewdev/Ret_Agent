import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from huggingface_hub import InferenceClient

# ----------------------------------------
# CONFIG
# ----------------------------------------
HF_TOKEN = os.getenv("HF_TOKEN", "add your token")
MODEL    = os.getenv("HF_MODEL", "meta-llama/Meta-Llama-3-8B-Instruct")
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "512"))
MAX_CONTEXT_CHARS = 12000

client = InferenceClient(model=MODEL, token=HF_TOKEN)

# ----------------------------------------
# SCHEMAS
# ----------------------------------------
class Document(BaseModel):
    title: str
    text: str
    score: float = 0.0

# class LLMRequest(BaseModel):
#     question: str
#     documents: list[Document]
#     max_tokens: int = MAX_TOKENS
class LLMRequest(BaseModel):
    question: str
    documents: list[Document]
    reasoning_chains: list = []
    max_tokens: int = MAX_TOKENS

class LLMResponse(BaseModel):
    question: str
    answer: str
    model: str

# ----------------------------------------
# APP
# ----------------------------------------
app = FastAPI()

@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL}

@app.post("/answer", response_model=LLMResponse)
def answer(req: LLMRequest):
    try:
        # build context from retrieved documents
        context_parts = []
        for i, doc in enumerate(req.documents, 1):
            context_parts.append(
                f"[{i}] {doc.title}\n{doc.text}"
            )
        context = "\n\n".join(context_parts)
        context = context[:MAX_CONTEXT_CHARS]

        system_prompt = (
            "You are a helpful assistant. "
            "Answer the question using ONLY the provided context. "
            "If the answer is not in the context, say \"I don't know based on the provided context.\""
            "Cite the source number like [1] or [2] when you use information from it."
        )

        # user_prompt = (
        #     f"Context:\n{context}\n\n"
        #     f"Question: {req.question}\n\n"
        #     f"Answer:"
        # )
        user_prompt = (
            f"Reasoning Chains:\n{req.reasoning_chains}\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {req.question}\n\n"
            f"Answer:"
        )

        response = client.chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt}
            ],
            max_tokens=req.max_tokens,
            timeout=120
        )

        answer_text = response.choices[0].message.content.strip()

        return LLMResponse(
            question=req.question,
            answer=answer_text,
            model=MODEL
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))