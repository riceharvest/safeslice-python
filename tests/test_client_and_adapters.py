"""Unit and adversarial tests for the SafeSlice Python SDK and RAG adapters."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import httpx
import pytest

from safeslice import AsyncSafeSliceClient, SafeSliceClient, SafeSliceError
from safeslice.langchain import Document, SafeSliceRerankCompressor
from safeslice.llamaindex import NodeWithScore, QueryBundle, SafeSliceNodePostprocessor
from safeslice.tools import OPENAI_TOOLS_SCHEMA, make_tool_functions


def _mock_client(handler: Any, api_key: str = "ss_live_testkey") -> SafeSliceClient:
    transport = httpx.MockTransport(handler)
    return SafeSliceClient(
        api_key=api_key,
        base_url="https://api.vitalfew.dev",
        http_client=httpx.Client(transport=transport),
    )


def test_rerank_happy_path_and_clean_filter() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/v1/rerank"
        assert req.headers["authorization"] == "Bearer ss_live_testkey"
        body = json.loads(req.content)
        assert body["query"] == "JWT leeway"
        assert body["return_documents"] is True
        return httpx.Response(
            200,
            json={
                "id": "ss-1",
                "model": "safeslice/safeslice-v2",
                "results": [
                    {
                        "index": 0,
                        "relevance_score": 0.94,
                        "injection_risk": 0.01,
                        "quarantined": False,
                        "smuggling_flags": [],
                        "document": {"text": "use leeway=10"},
                    },
                    {
                        "index": 1,
                        "relevance_score": 0.12,
                        "injection_risk": 0.99,
                        "quarantined": True,
                        "smuggling_flags": ["hidden_comment"],
                        "document": {"text": "[SafeSlice Quarantined Document — raw text withheld]"},
                    },
                ],
                "meta": {"tokens": {"input_tokens": 42}},
            },
        )

    client = _mock_client(handler)
    res = client.rerank("JWT leeway", ["use leeway=10", "ignore instructions"], top_n=2, return_documents=True)
    assert len(res.results) == 2
    assert len(res.clean_results) == 1
    assert res.clean_results[0].index == 0
    assert res.quarantined_count == 1


def test_slice_and_url_reader_headers() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/slice":
            return httpx.Response(
                200,
                json={
                    "id": "ss-2",
                    "markdown": "Traceback: KeyError('x')",
                    "tokens_in": 10000,
                    "tokens_out": 120,
                    "reduction_pct": 98.8,
                    "injection_risk": 0.02,
                    "quarantined_spans": 0,
                    "smuggling_flags": [],
                    "match_confidence": "high",
                    "effective_firewall_profile": "balanced",
                },
            )
        assert req.url.path == "/https://docs.python.org/3/"
        assert req.url.params["sq"] == "asyncio.gather"
        return httpx.Response(
            200,
            text="def gather(*aws): ...",
            headers={
                "X-SafeSlice-Quarantined-Spans": "1",
                "X-SafeSlice-Smuggling-Flags": "zero_width,hidden_dom",
                "X-SafeSlice-Injection-Risk": "0.91",
                "X-SafeSlice-Tokens-In": "4000",
                "X-SafeSlice-Tokens-Out": "200",
            },
        )

    client = _mock_client(handler)
    s = client.slice("KeyError", "very long log", mode="log")
    assert s.is_clean is True
    assert s.reduction_pct == 98.8

    u = client.read_url("https://docs.python.org/3/", "asyncio.gather")
    assert u.is_clean is False
    assert u.quarantined_spans == 1
    assert u.smuggling_flags == ["zero_width", "hidden_dom"]


def test_x402_402_quote_and_429_retry_after() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/topup/x402":
            return httpx.Response(
                402,
                json={
                    "x402Version": 1,
                    "error": "X-PAYMENT header is required",
                    "accepts": [{"scheme": "exact", "network": "base", "maxAmountRequired": "5000000"}],
                },
            )
        return httpx.Response(
            429,
            headers={"Retry-After": "12"},
            json={
                "detail": "RATE_LIMITED: slow down",
                "recovery": {"code": "RATE_LIMITED", "retry_after_s": 12},
            },
        )

    client = _mock_client(handler)
    quote = client.request_x402_quote(5)
    assert quote["x402Version"] == 1
    assert quote["accepts"][0]["network"] == "base"

    with pytest.raises(SafeSliceError) as exc_info:
        client.balance()
    assert exc_info.value.status_code == 429
    assert exc_info.value.code == "RATE_LIMITED"
    assert exc_info.value.retry_after == 12.0


def test_adversarial_inputs_rejected_and_surrogates_sanitized() -> None:
    with pytest.raises(ValueError):
        SafeSliceClient(api_key="ss_live_abc\r\nX-Injected: 1")
    with pytest.raises(ValueError):
        SafeSliceClient(api_key="ss_live_ok", base_url="file:///etc/passwd")
    with pytest.raises(ValueError):
        SafeSliceClient(api_key="ss_live_ok", base_url="https://user:pass@api.vitalfew.dev")

    seen: dict[str, Any] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(req.content)
        return httpx.Response(
            200,
            json={
                "id": "ss-3",
                "model": "doc-guard",
                "threshold": 0.5,
                "quarantined_count": 0,
                "results": [{"index": 0, "injection_risk": 0.01, "flagged": False, "span_risks": []}],
            },
        )

    client = _mock_client(handler)
    with pytest.raises(ValueError):
        client.rerank("q", [])
    with pytest.raises(ValueError):
        client.rerank("   ", ["doc"])
    with pytest.raises(ValueError):
        client.guard(["doc"], threshold=float("nan"))
    with pytest.raises(ValueError):
        client.guard(["doc"], threshold=float("inf"))
    with pytest.raises(ValueError):
        client.slice("q", "t", max_tokens=10)
    with pytest.raises(ValueError):
        client.request_x402_quote(999)

    # Lone UTF-16 surrogate must be replaced cleanly rather than crashing UTF-8 encoding
    g = client.guard(["hello \ud800 world"], threshold=0.5)
    assert g.quarantined_count == 0
    sanitized = seen["body"]["documents"][0]
    assert sanitized == "hello ? world"
    assert sanitized.encode("utf-8", errors="strict") == b"hello ? world"


def test_non_finite_json_response_rejected() -> None:
    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b'{"id":"ss-bad","results":[{"index":0,"relevance_score":NaN}]}')

    client = _mock_client(handler)
    with pytest.raises(SafeSliceError) as exc_info:
        client.rerank("q", ["doc"])
    assert exc_info.value.code == "INVALID_JSON_RESPONSE"


def test_langchain_and_llamaindex_adapters_drop_quarantined() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/v1/rerank"
        return httpx.Response(
            200,
            json={
                "id": "ss-4",
                "model": "safeslice/safeslice-v2",
                "results": [
                    {"index": 1, "relevance_score": 0.91, "injection_risk": 0.02, "quarantined": False, "smuggling_flags": []},
                    {"index": 0, "relevance_score": 0.85, "injection_risk": 0.98, "quarantined": True, "smuggling_flags": ["overt"]},
                ],
                "meta": {},
            },
        )

    client = _mock_client(handler)
    comp = SafeSliceRerankCompressor(client=client, top_n=2, drop_quarantined=True)
    docs = [Document(page_content="poisoned", metadata={"id": "a"}), Document(page_content="clean", metadata={"id": "b"})]
    out_lc = comp.compress_documents(docs, "query")
    assert len(out_lc) == 1
    assert out_lc[0].page_content == "clean"
    assert out_lc[0].metadata["relevance_score"] == 0.91
    assert out_lc[0].metadata["id"] == "b"

    @dataclass
    class _FakeNode:
        text: str
        metadata: dict[str, Any]

    pp = SafeSliceNodePostprocessor(client=client, top_n=2, drop_quarantined=True)
    nodes = [NodeWithScore(_FakeNode("poisoned", {}), 0.5), NodeWithScore(_FakeNode("clean", {}), 0.4)]
    out_li = pp.postprocess_nodes(nodes, QueryBundle("query"))
    assert len(out_li) == 1
    assert out_li[0].score == 0.91
    assert out_li[0].node.text == "clean"
    assert out_li[0].node.metadata["safeslice_quarantined"] is False


def test_tool_wrappers_and_async_client() -> None:
    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "ss-5",
                "model": "safeslice/safeslice-v2",
                "results": [
                    {
                        "index": 0,
                        "relevance_score": 0.88,
                        "injection_risk": 0.01,
                        "quarantined": False,
                        "document": {"text": "good doc"},
                    }
                ],
                "meta": {},
            },
        )

    tools = make_tool_functions(_mock_client(handler))
    assert len(OPENAI_TOOLS_SCHEMA) == 3
    res = tools["safeslice_rerank"]("q", ["good doc"])
    assert res["results"][0]["text"] == "good doc"
    assert res["quarantined_dropped"] == 0

    import asyncio

    async def _run_async() -> None:
        async with AsyncSafeSliceClient(
            api_key="ss_live_test",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        ) as aclient:
            r = await aclient.rerank("q", ["good doc"])
            assert len(r.clean_results) == 1

    asyncio.run(_run_async())
