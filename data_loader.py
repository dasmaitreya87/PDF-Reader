# data_loader.py
import json
import logging
from google import genai
from google.genai.types import EmbedContentConfig
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from dotenv import load_dotenv
from typing import List, Any

load_dotenv()

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Init client (will read GEMINI_API_KEY or use Vertex settings from env)
client = genai.Client()

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 3072
splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)


def load_and_chunk_pdf(path: str) -> List[str]:
    docs = PDFReader().load_data(file=path)
    texts = [d.text for d in docs if getattr(d, "text", None)]
    chunks = []
    for t in texts:
        chunks.extend(splitter.split_text(t))
    return chunks


def _try_get_values_from_obj(obj: Any):
    """
    Try to extract a list/sequence of floats from an embedding element object/dict.
    Returns a list of floats or None.
    """
    # Common attribute names across various SDK versions
    attr_names = ["values", "embedding", "vector", "embeddings", "value", "values_list"]
    if obj is None:
        return None

    # If it's already a list of floats, accept it directly
    if isinstance(obj, (list, tuple)):
        # ensure elements are numeric-typed
        if all(isinstance(x, (float, int)) for x in obj):
            return list(obj)

    # If dict-like
    if isinstance(obj, dict):
        for k in attr_names:
            if k in obj:
                cand = obj[k]
                if isinstance(cand, (list, tuple)) and all(isinstance(x, (float, int)) for x in cand):
                    return list(cand)
                # if nested dict (e.g. {"embedding": {"values": [...]}})
                if isinstance(cand, dict):
                    for nested_k in attr_names:
                        if nested_k in cand and isinstance(cand[nested_k], (list, tuple)):
                            return list(cand[nested_k])

    # If object with attributes
    for k in attr_names:
        if hasattr(obj, k):
            cand = getattr(obj, k)
            if isinstance(cand, (list, tuple)) and all(isinstance(x, (float, int)) for x in cand):
                return list(cand)
            # sometimes nested attribute objects
            if hasattr(cand, "__dict__"):
                for nested_k in attr_names:
                    nested = getattr(cand, nested_k, None)
                    if isinstance(nested, (list, tuple)) and all(isinstance(x, (float, int)) for x in nested):
                        return list(nested)

    # Try "to_dict" or similar
    if hasattr(obj, "to_dict"):
        try:
            d = obj.to_dict()
            return _try_get_values_from_obj(d)
        except Exception:
            pass

    # Give up
    return None


def _extract_embeddings_generic(response: Any) -> List[List[float]]:
    """
    Walk common patterns in the response and extract a list of embedding vectors.
    This handles variations across SDK versions.
    """
    # 1) top-level 'embeddings' attribute (list)
    if hasattr(response, "embeddings"):
        emb_list = getattr(response, "embeddings")
        results = []
        for e in emb_list:
            vals = _try_get_values_from_obj(e)
            if vals is None:
                # try common nested possibilities
                # e may be {"embedding": {"values": [...]}} or {"data": {"embedding": [...]}}
                if hasattr(e, "data"):
                    data_e = getattr(e, "data")
                    vals = _try_get_values_from_obj(data_e)
            if vals is None:
                raise RuntimeError(f"Unable to extract values from embedding element: {repr(e)[:400]}")
            results.append(vals)
        return results

    # 2) top-level 'data' (like OpenAI-like: response.data -> list with 'embedding')
    if hasattr(response, "data"):
        data = getattr(response, "data")
        if isinstance(data, (list, tuple)):
            results = []
            for item in data:
                vals = _try_get_values_from_obj(item)
                if vals is None and isinstance(item, dict) and "embedding" in item:
                    vals = _try_get_values_from_obj(item["embedding"])
                if vals is None:
                    # last resort: whole item
                    vals = _try_get_values_from_obj(item)
                if vals is None:
                    raise RuntimeError(f"Unable to extract values from data element: {repr(item)[:400]}")
                results.append(vals)
            return results

    # 3) dict-like response (when SDK returns a mapping)
    if isinstance(response, dict):
        # common keys to check
        for topk in ("embeddings", "data", "predictions", "outputs", "results"):
            if topk in response:
                arr = response[topk]
                if isinstance(arr, (list, tuple)):
                    results = []
                    for item in arr:
                        vals = _try_get_values_from_obj(item)
                        if vals is None:
                            # try some nested patterns
                            if isinstance(item, dict):
                                for candidate_key in ("embedding", "values", "vector"):
                                    if candidate_key in item:
                                        vals = _try_get_values_from_obj(item[candidate_key])
                                        if vals:
                                            break
                        if vals is None:
                            raise RuntimeError(f"Unable to extract values from element in response['{topk}']: {repr(item)[:400]}")
                        results.append(vals)
                    return results

    # 4) Some SDKs might return response with attribute 'predictions' or 'outputs'
    if hasattr(response, "predictions"):
        preds = getattr(response, "predictions")
        if isinstance(preds, (list, tuple)):
            results = []
            for p in preds:
                vals = _try_get_values_from_obj(p)
                if vals is None:
                    # nested common keys
                    if isinstance(p, dict):
                        for k in ("embedding", "embeddings", "values", "vector"):
                            if k in p:
                                vals = _try_get_values_from_obj(p[k])
                                if vals:
                                    break
                if vals is None:
                    raise RuntimeError(f"Unable to extract values from prediction element: {repr(p)[:400]}")
                results.append(vals)
            return results

    # If nothing matched, return empty (caller will log/raise)
    return []


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Generate embeddings for the provided texts using Google GenAI (Gemini).
    Returns list of embedding vectors (each is a list of floats).
    """
    if not texts:
        return []

    config = EmbedContentConfig(output_dimensionality=EMBED_DIM)

    # call the SDK
    response = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=config,
    )

    # Try to extract embeddings robustly
    try:
        embeddings = _extract_embeddings_generic(response)
    except Exception as e:
        # Log helpful debug information before re-raising
        # Try a compact JSON-friendly serialization of the response
        try:
            # many SDK objects are not JSON-serializable; attempt safe conversion
            resp_repr = None
            # First try dict conversion
            if hasattr(response, "to_dict"):
                resp_repr = response.to_dict()
            elif isinstance(response, dict):
                resp_repr = response
            else:
                # fallback: try __dict__ and limited str()
                resp_repr = getattr(response, "__dict__", None) or str(response)
        except Exception:
            resp_repr = str(response)

        # Keep the print/log short to avoid huge dumps - use json dumps with safe fallback
        try:
            compact = json.dumps(resp_repr, default=str)[:5000]
        except Exception:
            compact = str(resp_repr)[:5000]

        logger.error("Failed to parse embedding response. exception=%s", repr(e))
        logger.error("Embedding response sample (truncated): %s", compact)
        # Re-raise with helpful message
        raise RuntimeError(
            "Unexpected embedding response format. See logs for a truncated sample of the response. "
            "If you want me to patch this further, paste the logged sample here."
        ) from e

    # Sanity check
    if len(embeddings) != len(texts):
        logger.error("Embedding count mismatch: got %d embeddings for %d inputs", len(embeddings), len(texts))
        raise RuntimeError(f"Embeddings count mismatch: got {len(embeddings)} embeddings for {len(texts)} inputs")

    return embeddings
