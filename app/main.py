"""FastAPI backend exposing POST /upload, POST /chat, and GET /images/{topic_id}."""

import os
import tempfile
import uuid
from typing import Literal

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from . import chunker
from . import config as C
from . import extract
from . import images
from . import llm
from . import rag
from . import store

app = FastAPI(title="AI Tutor", description="RAG-based AI Tutor with automatic image retrieval")
app.mount("/static", StaticFiles(directory="static"), name="static")

IMAGES = images.load_images()
IMG_VECS = None  # built lazily on first use so the server starts even if Ollama is slow


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.get("/health")
def health():
    missing_imgs = [
        it["filename"]
        for it in IMAGES
        if not os.path.exists(os.path.join(C.IMAGES_DIR, it["filename"]))
    ]
    return {
        "status": "ok",
        "fake_models": C.FAKE_MODELS,
        "embed_model": C.EMBED_MODEL,
        "chat_model": C.CHAT_MODEL,
        "hybrid_alpha": C.HYBRID_ALPHA,
        "images_configured": len(IMAGES),
        "images_missing": missing_imgs,
    }


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only .pdf files are accepted")

    data = await file.read()
    if len(data) > C.MAX_PDF_MB * 1024 * 1024:
        raise HTTPException(413, f"PDF larger than {C.MAX_PDF_MB} MB")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "File is not a real PDF")

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as t:
        t.write(data)
        path = t.name

    try:
        pages = extract.extract_pages(path)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    finally:
        if os.path.exists(path):
            os.unlink(path)

    chunks = chunker.chunk_pages(pages)
    if not chunks:
        raise HTTPException(422, "No usable text found")

    try:
        vecs = []
        for i in range(0, len(chunks), 16):  # batch to stay inside model limits
            batch = [llm.format_doc(c["text"]) for c in chunks[i : i + 16]]
            vecs.append(llm.embed(batch))
    except llm.LLMUnavailableError as e:
        raise HTTPException(503, str(e)) from e

    topic_id = uuid.uuid4().hex[:12]
    store.save(topic_id, chunks, np.vstack(vecs))
    return {"topicId": topic_id, "pages": len(pages), "chunks": len(chunks)}


class HistoryTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=1000)


class ChatIn(BaseModel):
    topicId: str
    question: str = Field(min_length=2, max_length=500)
    history: list[HistoryTurn] | None = Field(default=None, max_length=10)

    @field_validator("question")
    @classmethod
    def must_not_be_blank(cls, v: str) -> str:
        stripped = v.strip()
        if len(stripped) < 2:
            raise ValueError("Question must contain at least 2 non-whitespace characters")
        return stripped


@app.post("/chat")
def chat(body: ChatIn):
    global IMG_VECS
    try:
        t = store.load(body.topicId)
    except ValueError as e:
        raise HTTPException(400, "Invalid topicId") from e

    if t is None:
        raise HTTPException(404, "Unknown topicId - upload a PDF first")

    chunks, vecs = t
    q = body.question
    hist = [h.model_dump() for h in body.history] if body.history else None

    try:
        res = rag.answer(q, chunks, vecs, history=hist)
        img = None
        if res["grounded"]:
            if IMG_VECS is None:
                IMG_VECS = images.build_image_index(IMAGES)
            img_query = res["rewritten_query"] or q
            img = images.pick_image(
                img_query, res["answer"], IMAGES, IMG_VECS, grounded=res["grounded"]
            )
    except llm.LLMUnavailableError as e:
        raise HTTPException(503, str(e)) from e

    return {
        "answer": res["answer"],
        "image": img,
        "sources": res["sources"],
        "debug": {
            "top_score": round(res["top_score"], 3),
            "grounded": res["grounded"],
            "guard": res["guard"],
            "rewritten_query": res["rewritten_query"],
            "image_score": img["score"] if img else None,
        },
    }


@app.get("/images/{topic_id}")
def list_images(topic_id: str):
    try:
        t = store.load(topic_id)
    except ValueError as e:
        raise HTTPException(400, "Invalid topicId") from e

    if t is None:
        raise HTTPException(404, "Unknown topicId")

    return [
        {
            **it,
            "url": f"/static/images/{it['filename']}",
            "available": os.path.exists(os.path.join(C.IMAGES_DIR, it["filename"])),
        }
        for it in IMAGES
    ]
