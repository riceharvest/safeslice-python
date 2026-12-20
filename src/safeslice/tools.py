"""Framework-agnostic agent tool wrappers (OpenAI Agents SDK, PydanticAI, CrewAI)."""
from __future__ import annotations

from typing import Any, Callable

from .client import SafeSliceClient

OPENAI_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "safeslice_read_url",
            "description": (
                "Fetch a public URL, scrub hidden DOM/Unicode smuggling and indirect prompt injections, "
                "and return a verbatim query-focused markdown slice."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Public http(s) URL to fetch and slice."},
                    "query": {"type": "string", "description": "Specific question, error, or symbol to extract."},
                    "max_tokens": {"type": "integer", "minimum": 64, "maximum": 8192},
                    "firewall_profile": {"type": "string", "enum": ["balanced", "strict", "high_precision"]},
                },
                "required": ["url", "query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "safeslice_slice_text",
            "description": "Verbatim-slice a large document or CI/build log with prompt-injection screening.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Question, symbol, or error message."},
                    "text": {"type": "string", "description": "Raw document or CI log text."},
                    "mode": {"type": "string", "enum": ["text", "log"], "default": "text"},
                    "max_tokens": {"type": "integer", "minimum": 64, "maximum": 8192},
                },
                "required": ["query", "text"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "safeslice_rerank",
            "description": "Rerank candidate passages and drop prompt-injected documents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "documents": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 256},
                    "top_n": {"type": "integer", "minimum": 1, "maximum": 256},
                },
                "required": ["query", "documents"],
                "additionalProperties": False,
            },
        },
    },
]


def make_tool_functions(client: SafeSliceClient) -> dict[str, Callable[..., dict[str, Any]]]:
    """Return plain Python callables suitable for PydanticAI, CrewAI, or function-calling loops."""

    def safeslice_read_url(
        url: str,
        query: str,
        max_tokens: int | None = None,
        firewall_profile: str = "balanced",
    ) -> dict[str, Any]:
        res = client.read_url(url, query, max_tokens=max_tokens, firewall_profile=firewall_profile)
        return {
            "url": res.url,
            "markdown": res.markdown,
            "is_clean": res.is_clean,
            "quarantined_spans": res.quarantined_spans,
            "smuggling_flags": res.smuggling_flags,
            "injection_risk": res.injection_risk,
        }

    def safeslice_slice_text(
        query: str,
        text: str,
        mode: str = "text",
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        res = client.slice(query, text, mode=mode, max_tokens=max_tokens)
        return {
            "markdown": res.markdown,
            "is_clean": res.is_clean,
            "quarantined_spans": res.quarantined_spans,
            "smuggling_flags": res.smuggling_flags,
            "reduction_pct": res.reduction_pct,
        }

    def safeslice_rerank(query: str, documents: list[str], top_n: int = 5) -> dict[str, Any]:
        res = client.rerank(query, documents, top_n=top_n, return_documents=True)
        return {
            "results": [
                {
                    "index": r.index,
                    "relevance_score": r.relevance_score,
                    "text": (r.document or {}).get("text", ""),
                    "injection_risk": r.injection_risk,
                }
                for r in res.clean_results
            ],
            "quarantined_dropped": res.quarantined_count,
        }

    return {
        "safeslice_read_url": safeslice_read_url,
        "safeslice_slice_text": safeslice_slice_text,
        "safeslice_rerank": safeslice_rerank,
    }
