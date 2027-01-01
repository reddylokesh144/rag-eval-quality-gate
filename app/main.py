from fastapi import FastAPI
from pydantic import BaseModel
from app.rag_pipeline import answer_query

# Thin HTTP wrapper so the RAG pipeline can be served as a local API.
app = FastAPI(title="RAG Quality Gate Service")


class AskRequest(BaseModel):
    # Enforces a JSON body like {"question": "..."} and returns 422 if missing.
    question: str


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    # Delegate straight to the shared pipeline so API behavior matches eval runs.
    return answer_query(req.question)