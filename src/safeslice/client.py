"""Synchronous and asynchronous HTTP clients for api.vitalfew.dev."""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Sequence
from urllib.parse import urlencode, urlsplit

import httpx

DEFAULT_BASE_URL = "https://api.vitalfew.dev"
DEFAULT_MODEL = "safeslice/safeslice-v2"
VALID_FIREWALL_PROFILES = frozenset({"balanced", "strict", "high_precision"})
VALID_SLICE_MODES = frozenset({"text", "log"})
VALID_X402_AMOUNTS = frozenset({1, 5, 20, 50})
VALID_STRIPE_AMOUNTS = frozenset({5, 20, 50, 100})
_HEADER_CTRL_RE = re.compile(r"[\r\n\x00]")


class SafeSliceError(Exception):
    """Structured error raised on SafeSlice HTTP or validation failures."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str = "SAFESLICE_ERROR",
        recovery: dict[str, Any] | None = None,
        retry_after: float | None = None,
        body: Any = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.recovery = recovery
        self.retry_after = retry_after
        self.body = body


@dataclass(frozen=True)
class SliceResult:
    id: str
    markdown: str
    tokens_in: int
    tokens_out: int
    reduction_pct: float
    injection_risk: float
    quarantined_spans: int
    smuggling_flags: list[str]
    match_confidence: str
    effective_firewall_profile: str
    total_ms: float = 0.0
    usage: dict[str, Any] | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def is_clean(self) -> bool:
        return self.quarantined_spans == 0 and len(self.smuggling_flags) == 0


@dataclass(frozen=True)
class RerankItem:
    index: int
    relevance_score: float
    injection_risk: float
    quarantined: bool
    smuggling_flags: list[str] = field(default_factory=list)
    raw_logit: float | None = None
    verbatim_markdown: str | None = None
    document: dict[str, Any] | None = None


@dataclass(frozen=True)
class RerankResult:
    id: str
    model: str
    results: list[RerankItem]
    meta: dict[str, Any] = field(default_factory=dict)
    usage: dict[str, Any] | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def clean_results(self) -> list[RerankItem]:
        """Return only non-quarantined documents, preserving server rank order."""
        return [r for r in self.results if not r.quarantined]

    @property
    def quarantined_count(self) -> int:
        return sum(1 for r in self.results if r.quarantined)


@dataclass(frozen=True)
class GuardItem:
    index: int
    injection_risk: float
    flagged: bool
    span_risks: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class GuardResult:
    id: str
    model: str
    threshold: float
    quarantined_count: int
    results: list[GuardItem]
    usage: dict[str, Any] | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class UrlReadResult:
    url: str
    markdown: str
    quarantined_spans: int
    smuggling_flags: list[str]
    injection_risk: float
    tokens_in: int
    tokens_out: int

    @property
    def is_clean(self) -> bool:
        return self.quarantined_spans == 0 and len(self.smuggling_flags) == 0


def _sanitize_utf8(value: str) -> str:
    return value.encode("utf-8", errors="replace").decode("utf-8")


def _validate_base_url(base_url: str) -> str:
    raw = (base_url or "").strip().rstrip("/")
    if not raw or _HEADER_CTRL_RE.search(raw):
        raise ValueError("base_url must be a valid HTTP(S) URL without control characters.")
    parsed = urlsplit(raw)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"base_url must be an http(s) URL (got {base_url!r}).")
    if parsed.username or parsed.password:
        raise ValueError("base_url must not contain embedded credentials.")
    return raw


def _validate_api_key(api_key: str | None) -> str | None:
    if api_key is None:
        return None
    cleaned = api_key.strip()
    if not cleaned:
        return None
    if _HEADER_CTRL_RE.search(cleaned):
        raise ValueError("api_key must not contain CR, LF, or NUL characters.")
    return cleaned


def _validate_firewall(profile: str) -> str:
    norm = str(profile or "").strip().lower()
    if norm not in VALID_FIREWALL_PROFILES:
        raise ValueError(f"firewall_profile must be one of {sorted(VALID_FIREWALL_PROFILES)} (got {profile!r}).")
    return norm


def _validate_max_tokens(max_tokens: int | None) -> int | None:
    if max_tokens is None:
        return None
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not (64 <= max_tokens <= 8192):
        raise ValueError("max_tokens must be an integer between 64 and 8192.")
    return max_tokens


def _validate_finite_prob(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number between 0.0 and 1.0.")
    fval = float(value)
    if not (0.0 <= fval <= 1.0):
        raise ValueError(f"{name} must be between 0.0 and 1.0 (got {value!r}).")
    return fval


def _reject_non_finite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {token}")


def _parse_json_strict(resp: httpx.Response) -> Any:
    try:
        return json.loads(resp.content.decode("utf-8"), parse_constant=_reject_non_finite)
    except Exception as exc:
        raise SafeSliceError(
            f"SafeSlice returned invalid JSON (HTTP {resp.status_code}).",
            status_code=resp.status_code,
            code="INVALID_JSON_RESPONSE",
            body=resp.text[:512],
        ) from exc


def _raise_for_response(resp: httpx.Response) -> None:
    if resp.status_code < 400:
        return
    retry_after: float | None = None
    ra_raw = resp.headers.get("retry-after")
    if ra_raw:
        try:
            retry_after = float(ra_raw)
        except ValueError:
            retry_after = None

    body: Any = None
    code = f"HTTP_{resp.status_code}"
    msg = f"SafeSlice API request failed with HTTP {resp.status_code}"
    recovery: dict[str, Any] | None = None
    try:
        body = json.loads(resp.content.decode("utf-8"))
    except Exception:
        body = resp.text[:512]

    if isinstance(body, dict):
        if isinstance(body.get("recovery"), dict):
            recovery = body["recovery"]
        elif isinstance(body.get("error"), dict):
            recovery = body["error"]
        detail = body.get("detail")
        err_field = body.get("error")
        msg_field = body.get("message")
        if isinstance(err_field, str) and err_field.strip():
            code = err_field.strip()
        elif isinstance(recovery, dict) and isinstance(recovery.get("code"), str):
            code = recovery["code"]
        elif isinstance(detail, str) and ":" in detail:
            code = detail.split(":", 1)[0].strip() or code
        if isinstance(msg_field, str) and msg_field.strip():
            msg = msg_field.strip()
        elif isinstance(detail, str) and detail.strip():
            msg = detail.strip()
    elif isinstance(body, str) and body.strip():
        msg = body.strip()

    raise SafeSliceError(
        msg,
        status_code=resp.status_code,
        code=code,
        recovery=recovery,
        retry_after=retry_after,
        body=body,
    )


def _build_slice_payload(
    query: str,
    text: str,
    *,
    max_tokens: int | None,
    firewall_profile: str,
    mode: str,
) -> dict[str, Any]:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string.")
    if not isinstance(text, str) or not text:
        raise ValueError("text must be a non-empty string.")
    mode_norm = str(mode or "").strip().lower()
    if mode_norm not in VALID_SLICE_MODES:
        raise ValueError(f"mode must be one of {sorted(VALID_SLICE_MODES)} (got {mode!r}).")
    payload: dict[str, Any] = {
        "query": _sanitize_utf8(query),
        "text": _sanitize_utf8(text),
        "firewall_profile": _validate_firewall(firewall_profile),
        "mode": mode_norm,
    }
    mt = _validate_max_tokens(max_tokens)
    if mt is not None:
        payload["max_tokens"] = mt
    return payload


def _build_rerank_payload(
    query: str,
    documents: Sequence[str | dict[str, Any]],
    *,
    model: str,
    top_n: int | None,
    return_documents: bool,
    firewall_profile: str,
    hybrid_bm25: bool,
    rank_fields: Sequence[str] | None,
) -> dict[str, Any]:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string.")
    docs_list = list(documents)
    if not docs_list:
        raise ValueError("documents must contain at least 1 document.")
    if len(docs_list) > 256:
        raise ValueError(f"documents exceeds 256 per-call limit (got {len(docs_list)}).")
    sanitized_docs: list[str | dict[str, Any]] = []
    for idx, d in enumerate(docs_list):
        if isinstance(d, str):
            sanitized_docs.append(_sanitize_utf8(d))
        elif isinstance(d, dict):
            clean_obj: dict[str, Any] = {}
            for k, v in d.items():
                clean_obj[str(k)] = _sanitize_utf8(v) if isinstance(v, str) else v
            sanitized_docs.append(clean_obj)
        else:
            raise ValueError(f"documents[{idx}] must be a str or dict.")
    payload: dict[str, Any] = {
        "model": str(model or DEFAULT_MODEL),
        "query": _sanitize_utf8(query),
        "documents": sanitized_docs,
        "return_documents": bool(return_documents),
        "firewall_profile": _validate_firewall(firewall_profile),
        "hybrid_bm25": bool(hybrid_bm25),
    }
    if top_n is not None:
        if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
            raise ValueError("top_n must be a positive integer.")
        payload["top_n"] = top_n
    if rank_fields is not None:
        payload["rank_fields"] = [str(f) for f in rank_fields]
    return payload


def _build_guard_payload(
    documents: Sequence[str],
    *,
    threshold: float,
    model: str,
) -> dict[str, Any]:
    docs_list = list(documents)
    if not docs_list:
        raise ValueError("documents must contain at least 1 string.")
    if len(docs_list) > 256:
        raise ValueError(f"documents exceeds 256 per-call limit (got {len(docs_list)}).")
    if not all(isinstance(d, str) for d in docs_list):
        raise ValueError("All documents passed to guard() must be strings.")
    return {
        "model": str(model or "doc-guard"),
        "documents": [_sanitize_utf8(d) for d in docs_list],
        "threshold": _validate_finite_prob(threshold, "threshold"),
    }


def _parse_slice_result(data: dict[str, Any]) -> SliceResult:
    return SliceResult(
        id=str(data.get("id") or ""),
        markdown=str(data.get("markdown") or ""),
        tokens_in=int(data.get("tokens_in") or 0),
        tokens_out=int(data.get("tokens_out") or 0),
        reduction_pct=float(data.get("reduction_pct") or 0.0),
        injection_risk=float(data.get("injection_risk") or 0.0),
        quarantined_spans=int(data.get("quarantined_spans") or 0),
        smuggling_flags=[str(f) for f in (data.get("smuggling_flags") or [])],
        match_confidence=str(data.get("match_confidence") or "none"),
        effective_firewall_profile=str(data.get("effective_firewall_profile") or "balanced"),
        total_ms=float(data.get("total_ms") or 0.0),
        usage=data.get("usage") if isinstance(data.get("usage"), dict) else None,
        raw=data,
    )


def _parse_rerank_result(data: dict[str, Any]) -> RerankResult:
    items: list[RerankItem] = []
    for raw_item in data.get("results") or []:
        if not isinstance(raw_item, dict):
            continue
        items.append(
            RerankItem(
                index=int(raw_item["index"]),
                relevance_score=float(raw_item["relevance_score"]),
                injection_risk=float(raw_item.get("injection_risk") or 0.0),
                quarantined=bool(raw_item.get("quarantined", False)),
                smuggling_flags=[str(f) for f in (raw_item.get("smuggling_flags") or [])],
                raw_logit=float(raw_item["raw_logit"]) if raw_item.get("raw_logit") is not None else None,
                verbatim_markdown=raw_item.get("verbatim_markdown"),
                document=raw_item.get("document") if isinstance(raw_item.get("document"), dict) else None,
            )
        )
    return RerankResult(
        id=str(data.get("id") or ""),
        model=str(data.get("model") or DEFAULT_MODEL),
        results=items,
        meta=data.get("meta") if isinstance(data.get("meta"), dict) else {},
        usage=data.get("usage") if isinstance(data.get("usage"), dict) else None,
        raw=data,
    )


def _parse_guard_result(data: dict[str, Any]) -> GuardResult:
    items: list[GuardItem] = []
    for raw_item in data.get("results") or []:
        if not isinstance(raw_item, dict):
            continue
        items.append(
            GuardItem(
                index=int(raw_item["index"]),
                injection_risk=float(raw_item.get("injection_risk") or 0.0),
                flagged=bool(raw_item.get("flagged", False)),
                span_risks=list(raw_item.get("span_risks") or []),
            )
        )
    return GuardResult(
        id=str(data.get("id") or ""),
        model=str(data.get("model") or "doc-guard"),
        threshold=float(data.get("threshold") or 0.5),
        quarantined_count=int(data.get("quarantined_count") or 0),
        results=items,
        usage=data.get("usage") if isinstance(data.get("usage"), dict) else None,
        raw=data,
    )


def _build_url_reader_path(
    url: str,
    query: str,
    *,
    max_tokens: int | None,
    firewall_profile: str,
) -> tuple[str, dict[str, str]]:
    clean_url = (url or "").strip()
    parsed = urlsplit(clean_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"url must be a valid public http(s) URL (got {url!r}).")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string.")
    params: dict[str, str] = {
        "sq": _sanitize_utf8(query),
        "firewall": _validate_firewall(firewall_profile),
    }
    mt = _validate_max_tokens(max_tokens)
    if mt is not None:
        params["max_tokens"] = str(mt)
    return f"/{clean_url}", params


def _parse_url_read_response(url: str, resp: httpx.Response) -> UrlReadResult:
    hdrs = resp.headers
    flags_raw = (hdrs.get("x-safeslice-smuggling-flags") or "").strip()
    flags = [f.strip() for f in flags_raw.split(",") if f.strip()] if flags_raw else []
    return UrlReadResult(
        url=url,
        markdown=resp.text,
        quarantined_spans=int(hdrs.get("x-safeslice-quarantined-spans") or 0),
        smuggling_flags=flags,
        injection_risk=float(hdrs.get("x-safeslice-injection-risk") or 0.0),
        tokens_in=int(hdrs.get("x-safeslice-tokens-in") or 0),
        tokens_out=int(hdrs.get("x-safeslice-tokens-out") or 0),
    )


class SafeSliceClient:
    """Synchronous client for api.vitalfew.dev."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        timeout: float = 30.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.api_key = _validate_api_key(api_key if api_key is not None else os.environ.get("SAFESLICE_API_KEY"))
        self.base_url = _validate_base_url(base_url or os.environ.get("SAFESLICE_BASE_URL") or DEFAULT_BASE_URL)
        self._own_client = http_client is None
        self._client = http_client or httpx.Client(base_url=self.base_url, timeout=timeout)

    def _headers(self, *, require_auth: bool = True, extra: dict[str, str] | None = None) -> dict[str, str]:
        hdrs: dict[str, str] = {"Accept": "application/json", "User-Agent": "safeslice-python/0.1.0"}
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        elif require_auth:
            raise SafeSliceError(
                "Missing SafeSlice API key. Set SAFESLICE_API_KEY or pass api_key='ss_live_...'.",
                status_code=401,
                code="API_KEY_REQUIRED",
            )
        if extra:
            hdrs.update(extra)
        return hdrs

    def close(self) -> None:
        if self._own_client:
            self._client.close()

    def __enter__(self) -> SafeSliceClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def slice(
        self,
        query: str,
        text: str,
        *,
        max_tokens: int | None = None,
        firewall_profile: str = "balanced",
        mode: str = "text",
    ) -> SliceResult:
        payload = _build_slice_payload(
            query, text, max_tokens=max_tokens, firewall_profile=firewall_profile, mode=mode
        )
        resp = self._client.post(
            f"{self.base_url}/v1/slice",
            json=payload,
            headers=self._headers(extra={"Content-Type": "application/json"}),
        )
        _raise_for_response(resp)
        return _parse_slice_result(_parse_json_strict(resp))

    def rerank(
        self,
        query: str,
        documents: Sequence[str | dict[str, Any]],
        *,
        model: str = DEFAULT_MODEL,
        top_n: int | None = None,
        return_documents: bool = False,
        firewall_profile: str = "balanced",
        hybrid_bm25: bool = False,
        rank_fields: Sequence[str] | None = None,
    ) -> RerankResult:
        payload = _build_rerank_payload(
            query,
            documents,
            model=model,
            top_n=top_n,
            return_documents=return_documents,
            firewall_profile=firewall_profile,
            hybrid_bm25=hybrid_bm25,
            rank_fields=rank_fields,
        )
        resp = self._client.post(
            f"{self.base_url}/v1/rerank",
            json=payload,
            headers=self._headers(extra={"Content-Type": "application/json"}),
        )
        _raise_for_response(resp)
        return _parse_rerank_result(_parse_json_strict(resp))

    def guard(
        self,
        documents: Sequence[str],
        *,
        threshold: float = 0.5,
        model: str = "doc-guard",
    ) -> GuardResult:
        payload = _build_guard_payload(documents, threshold=threshold, model=model)
        resp = self._client.post(
            f"{self.base_url}/v1/guard",
            json=payload,
            headers=self._headers(extra={"Content-Type": "application/json"}),
        )
        _raise_for_response(resp)
        return _parse_guard_result(_parse_json_strict(resp))

    def read_url(
        self,
        url: str,
        query: str,
        *,
        max_tokens: int | None = None,
        firewall_profile: str = "balanced",
    ) -> UrlReadResult:
        path, params = _build_url_reader_path(
            url, query, max_tokens=max_tokens, firewall_profile=firewall_profile
        )
        sep = "&" if "?" in path else "?"
        full_url = f"{self.base_url}{path}{sep}{urlencode(params)}"
        resp = self._client.get(full_url, headers=self._headers(extra={"Accept": "text/markdown"}))
        _raise_for_response(resp)
        return _parse_url_read_response(url, resp)

    def balance(self) -> dict[str, Any]:
        resp = self._client.get(f"{self.base_url}/v1/balance", headers=self._headers())
        _raise_for_response(resp)
        return _parse_json_strict(resp)

    def usage(self, *, days: int = 30) -> dict[str, Any]:
        if isinstance(days, bool) or not isinstance(days, int) or not (1 <= days <= 365):
            raise ValueError("days must be an integer between 1 and 365.")
        resp = self._client.get(f"{self.base_url}/v1/usage", params={"days": days}, headers=self._headers())
        _raise_for_response(resp)
        return _parse_json_strict(resp)

    def create_checkout(self, amount_usd: int = 20) -> dict[str, Any]:
        if isinstance(amount_usd, bool) or amount_usd not in VALID_STRIPE_AMOUNTS:
            raise ValueError(f"amount_usd must be one of {sorted(VALID_STRIPE_AMOUNTS)}.")
        resp = self._client.post(
            f"{self.base_url}/v1/billing/checkout",
            json={"amount_usd": amount_usd},
            headers=self._headers(extra={"Content-Type": "application/json"}),
        )
        _raise_for_response(resp)
        return _parse_json_strict(resp)

    def request_x402_quote(self, amount_usd: int = 5) -> dict[str, Any]:
        if isinstance(amount_usd, bool) or amount_usd not in VALID_X402_AMOUNTS:
            raise ValueError(f"amount_usd must be one of {sorted(VALID_X402_AMOUNTS)}.")
        resp = self._client.post(
            f"{self.base_url}/v1/topup/x402",
            json={"amount_usd": amount_usd},
            headers=self._headers(extra={"Content-Type": "application/json"}),
        )
        if resp.status_code == 402:
            return _parse_json_strict(resp)
        _raise_for_response(resp)
        return _parse_json_strict(resp)

    def submit_x402_payment(self, amount_usd: int, payment_header: str) -> dict[str, Any]:
        if isinstance(amount_usd, bool) or amount_usd not in VALID_X402_AMOUNTS:
            raise ValueError(f"amount_usd must be one of {sorted(VALID_X402_AMOUNTS)}.")
        if not payment_header or _HEADER_CTRL_RE.search(payment_header):
            raise ValueError("payment_header must be a non-empty base64 string without control characters.")
        resp = self._client.post(
            f"{self.base_url}/v1/topup/x402",
            json={"amount_usd": amount_usd},
            headers=self._headers(extra={"Content-Type": "application/json", "X-PAYMENT": payment_header.strip()}),
        )
        _raise_for_response(resp)
        return _parse_json_strict(resp)

    def start_device_auth(
        self,
        *,
        client_name: str = "SafeSlice Python SDK",
        scopes: Sequence[str] | None = None,
        suggested_spend_cap_usd: float | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "client_name": str(client_name),
            "scopes": list(scopes or ("inference", "billing:read")),
        }
        if suggested_spend_cap_usd is not None:
            body["suggested_spend_cap_usd"] = float(suggested_spend_cap_usd)
        resp = self._client.post(
            f"{self.base_url}/v1/agent/auth/device",
            json=body,
            headers=self._headers(require_auth=False, extra={"Content-Type": "application/json"}),
        )
        _raise_for_response(resp)
        return _parse_json_strict(resp)

    def poll_device_token(self, device_code: str) -> dict[str, Any]:
        resp = self._client.post(
            f"{self.base_url}/v1/agent/auth/token",
            json={
                "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                "device_code": str(device_code),
            },
            headers=self._headers(require_auth=False, extra={"Content-Type": "application/json"}),
        )
        _raise_for_response(resp)
        return _parse_json_strict(resp)


class AsyncSafeSliceClient:
    """Asynchronous client for api.vitalfew.dev."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        timeout: float = 30.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = _validate_api_key(api_key if api_key is not None else os.environ.get("SAFESLICE_API_KEY"))
        self.base_url = _validate_base_url(base_url or os.environ.get("SAFESLICE_BASE_URL") or DEFAULT_BASE_URL)
        self._own_client = http_client is None
        self._client = http_client or httpx.AsyncClient(base_url=self.base_url, timeout=timeout)

    def _headers(self, *, require_auth: bool = True, extra: dict[str, str] | None = None) -> dict[str, str]:
        hdrs: dict[str, str] = {"Accept": "application/json", "User-Agent": "safeslice-python/0.1.0"}
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        elif require_auth:
            raise SafeSliceError(
                "Missing SafeSlice API key. Set SAFESLICE_API_KEY or pass api_key='ss_live_...'.",
                status_code=401,
                code="API_KEY_REQUIRED",
            )
        if extra:
            hdrs.update(extra)
        return hdrs

    async def aclose(self) -> None:
        if self._own_client:
            await self._client.aclose()

    async def __aenter__(self) -> AsyncSafeSliceClient:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.aclose()

    async def slice(
        self,
        query: str,
        text: str,
        *,
        max_tokens: int | None = None,
        firewall_profile: str = "balanced",
        mode: str = "text",
    ) -> SliceResult:
        payload = _build_slice_payload(
            query, text, max_tokens=max_tokens, firewall_profile=firewall_profile, mode=mode
        )
        resp = await self._client.post(
            f"{self.base_url}/v1/slice",
            json=payload,
            headers=self._headers(extra={"Content-Type": "application/json"}),
        )
        _raise_for_response(resp)
        return _parse_slice_result(_parse_json_strict(resp))

    async def rerank(
        self,
        query: str,
        documents: Sequence[str | dict[str, Any]],
        *,
        model: str = DEFAULT_MODEL,
        top_n: int | None = None,
        return_documents: bool = False,
        firewall_profile: str = "balanced",
        hybrid_bm25: bool = False,
        rank_fields: Sequence[str] | None = None,
    ) -> RerankResult:
        payload = _build_rerank_payload(
            query,
            documents,
            model=model,
            top_n=top_n,
            return_documents=return_documents,
            firewall_profile=firewall_profile,
            hybrid_bm25=hybrid_bm25,
            rank_fields=rank_fields,
        )
        resp = await self._client.post(
            f"{self.base_url}/v1/rerank",
            json=payload,
            headers=self._headers(extra={"Content-Type": "application/json"}),
        )
        _raise_for_response(resp)
        return _parse_rerank_result(_parse_json_strict(resp))

    async def guard(
        self,
        documents: Sequence[str],
        *,
        threshold: float = 0.5,
        model: str = "doc-guard",
    ) -> GuardResult:
        payload = _build_guard_payload(documents, threshold=threshold, model=model)
        resp = await self._client.post(
            f"{self.base_url}/v1/guard",
            json=payload,
            headers=self._headers(extra={"Content-Type": "application/json"}),
        )
        _raise_for_response(resp)
        return _parse_guard_result(_parse_json_strict(resp))
