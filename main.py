# main.py
import logging
import os
import uuid
from fastapi import FastAPI
from dotenv import load_dotenv

import inngest
import inngest.fast_api
from inngest.experimental import ai  # okay to keep if you use other helpers later

from google import genai
from google.genai import types

from data_loader import load_and_chunk_pdf, embed_texts
from vector_db import QdrantStorage
from custom_types import RAGChunkAndSrc, RAGUpsertResult, RAGSearchResult, RAGQueryResult

# load env first
load_dotenv()

# Basic logging
logger = logging.getLogger("uvicorn")
logger.setLevel(logging.INFO)

# make FastAPI app
app = FastAPI()

# create inngest client
inngest_client = inngest.Inngest(
    app_id="rag_app",
    logger=logger,
    is_production=False,
    serializer=inngest.PydanticSerializer(),
)

# Initialize Gemini (GenAI) client once
# The genai.Client will pick up GEMINI_API_KEY from env if present.
genai_client = genai.Client()

# choose a model (allow override from env)
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")  # change if needed


# ---------- Ingest function (unchanged behaviour) ----------
@inngest_client.create_function(
    fn_id="RAG: Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf"),
)
async def rag_ingest_pdf(ctx: inngest.Context):
    def _load(ctx: inngest.Context) -> RAGChunkAndSrc:
        pdf_path = ctx.event.data["pdf_path"]
        source_id = ctx.event.data.get("source_id", pdf_path)
        chunks = load_and_chunk_pdf(pdf_path)
        return RAGChunkAndSrc(chunk=chunks, source_id=source_id)

    def _upsert(chunks_and_src: RAGChunkAndSrc) -> RAGUpsertResult:
        chunks = chunks_and_src.chunk
        source_id = chunks_and_src.source_id
        vecs = embed_texts(chunks)
        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}-{i}")) for i in range(len(chunks))]
        payloads = [{"text": chunks[i], "source": source_id} for i in range(len(chunks))]
        QdrantStorage().upsert(ids, vecs, payloads)
        return RAGUpsertResult(ingested=len(chunks))

    # run the steps
    chunks_and_src = await ctx.step.run(
        "load-and-chunk", lambda: _load(ctx), output_type=RAGChunkAndSrc
    )

    ingested = await ctx.step.run(
        "embed-and-upsert",
        lambda: _upsert(chunks_and_src),
        output_type=RAGUpsertResult,
    )

    # return pydantic-serializable dict
    return ingested.model_dump()


# helper to defensively extract text from GenAI response
def _extract_text_from_genai_response(response) -> str:
    """
    Tries several common places the generated text may live in the GenAI SDK response.
    Returns a stripped string.
    """
    # direct attributes
    for attr in ("text", "output_text", "content"):
        if hasattr(response, attr):
            val = getattr(response, attr)
            if val:
                return str(val).strip()

    # outputs attribute (list)
    if hasattr(response, "outputs"):
        outs = getattr(response, "outputs")
        if isinstance(outs, (list, tuple)) and len(outs) > 0:
            first = outs[0]
            # object-like keys
            for key in ("content", "text", "output_text"):
                val = getattr(first, key, None)
                if val:
                    return str(val).strip()
            # dict-like
            if isinstance(first, dict):
                # some SDKs produce first["content"][0]["text"] or first["content"]
                # try several nested possibilities
                if "content" in first:
                    content = first["content"]
                    # content may be list of dicts, or string
                    if isinstance(content, str):
                        return content.strip()
                    if isinstance(content, (list, tuple)) and len(content) > 0:
                        elm = content[0]
                        if isinstance(elm, dict):
                            for k in ("text", "caption", "output_text"):
                                if k in elm and elm[k]:
                                    return str(elm[k]).strip()
                        else:
                            return str(elm).strip()
                for k in ("text", "output_text", "message"):
                    if k in first and first[k]:
                        return str(first[k]).strip()

    # dict-like top-level shapes
    if isinstance(response, dict):
        for top in ("text", "output_text", "content", "result", "outputs"):
            if top in response and response[top]:
                val = response[top]
                # if it's a list, try first element
                if isinstance(val, (list, tuple)) and len(val) > 0:
                    candidate = val[0]
                    if isinstance(candidate, (str, int, float)):
                        return str(candidate).strip()
                    if isinstance(candidate, dict):
                        for k in ("text", "content", "output_text"):
                            if k in candidate and candidate[k]:
                                return str(candidate[k]).strip()
                else:
                    return str(val).strip()

    # fallback to stringifying the response (shorten)
    try:
        s = str(response)
        return s.strip()
    except Exception:
        return ""


# ---------- Query function (uses Gemini for LLM) ----------
@inngest_client.create_function(
    fn_id="RAG: Query PDF",
    trigger=inngest.TriggerEvent(event="rag/query_pdf_ai"),
)
async def rag_query_pdf_ai(ctx: inngest.Context):
    # local search helper (synchronous)
    def _search(question: str, top_k: int = 5) -> RAGSearchResult:
        # embed the question and search in vector DB
        query_vec = embed_texts([question])[0]
        store = QdrantStorage()
        found = store.search(query_vec, top_k)
        return RAGSearchResult(contexts=found["contexts"], sources=found["sources"])

    # get inputs
    question = ctx.event.data["question"]
    top_k = int(ctx.event.data.get("top_k", 5))

    # run embed+search as a step
    found = await ctx.step.run(
        "embed-and-search",
        lambda: _search(question, top_k),
        output_type=RAGSearchResult,
    )

    # build context block
    context_block = "\n\n".join(f"- {c}" for c in found.contexts)

    user_content = (
        "You are an assistant that answers questions based only on the provided contexts.\n\n"
        f"Contexts:\n{context_block}\n\n"
        f"Question: {question}\n\n"
        "Answer the question based on the contexts above. If the answer is not present in the contexts, say you don't know."
    )

    # Call Gemini (GenAI) - use GenerateContentConfig to pass generation parameters
    try:
        response = genai_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=user_content,
            config=types.GenerateContentConfig(
                max_output_tokens=1024,
                temperature=0.2,
            ),
        )
    except Exception as e:
        logger.exception("GenAI model request failed: %s", e)
        raise

    # Defensive extraction
    answer = _extract_text_from_genai_response(response)
    if not answer:
        # If we couldn't extract anything meaningful, log a short repr of the response for debugging
        try:
            short = repr(response)[:2000]
        except Exception:
            short = str(response)[:2000]
        logger.error("Could not extract text from GenAI response. repr(response) (truncated): %s", short)

    # Return pydantic structured result (same shape as before)
    result = RAGQueryResult(answer=answer or "", sources=found.sources, num_contexts=len(found.contexts))
    return result.model_dump()


# expose inngest routes on the FastAPI app
inngest.fast_api.serve(app, inngest_client, functions=[rag_ingest_pdf, rag_query_pdf_ai])
