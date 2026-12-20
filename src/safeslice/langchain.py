"""LangChain BaseDocumentCompressor adapter for SafeSlice (/v1/rerank + optional /v1/slice)."""
from __future__ import annotations

from typing import Any, Sequence

from .client import DEFAULT_BASE_URL, DEFAULT_MODEL, SafeSliceClient

try:
    from langchain_core.callbacks.manager import Callbacks
    from langchain_core.documents import Document
    from langchain_core.documents.compressor import BaseDocumentCompressor

    _HAS_LANGCHAIN = True
except ImportError:  # pragma: no cover - fallback when langchain-core is not installed
    Callbacks = Any  # type: ignore[misc, assignment]
    _HAS_LANGCHAIN = False

    class Document:  # type: ignore[no-redef]
        def __init__(self, page_content: str, metadata: dict[str, Any] | None = None) -> None:
            self.page_content = page_content
            self.metadata = dict(metadata or {})

    class BaseDocumentCompressor:  # type: ignore[no-redef]
        pass


class SafeSliceRerankCompressor(BaseDocumentCompressor):
    """Rerank retrieved LangChain Documents via SafeSlice and quarantine prompt-injected chunks.

    Optionally calls `/v1/slice` on surviving documents exceeding `slice_threshold_chars`.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        top_n: int = 5,
        firewall_profile: str = "balanced",
        drop_quarantined: bool = True,
        hybrid_bm25: bool = False,
        slice_long_docs: bool = False,
        slice_threshold_chars: int = 6000,
        slice_max_tokens: int = 1200,
        client: SafeSliceClient | None = None,
    ) -> None:
        if _HAS_LANGCHAIN:
            super().__init__()
        self._client = client or SafeSliceClient(api_key=api_key, base_url=base_url)
        self._model = model
        self._top_n = top_n
        self._firewall_profile = firewall_profile
        self._drop_quarantined = drop_quarantined
        self._hybrid_bm25 = hybrid_bm25
        self._slice_long_docs = slice_long_docs
        self._slice_threshold_chars = slice_threshold_chars
        self._slice_max_tokens = slice_max_tokens

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Callbacks | None = None,
    ) -> Sequence[Document]:
        docs = list(documents)
        if not docs:
            return []
        ranked = self._client.rerank(
            query=query,
            documents=[d.page_content for d in docs],
            model=self._model,
            top_n=min(self._top_n, len(docs)),
            return_documents=False,
            firewall_profile=self._firewall_profile,
            hybrid_bm25=self._hybrid_bm25,
        )
        selected = ranked.clean_results if self._drop_quarantined else ranked.results
        out: list[Document] = []
        for item in selected:
            src = docs[item.index]
            content = src.page_content
            meta = dict(src.metadata)
            meta.update(
                {
                    "relevance_score": item.relevance_score,
                    "injection_risk": item.injection_risk,
                    "quarantined": item.quarantined,
                    "smuggling_flags": list(item.smuggling_flags),
                }
            )
            if self._slice_long_docs and not item.quarantined and len(content) > self._slice_threshold_chars:
                sliced = self._client.slice(
                    query=query,
                    text=content,
                    max_tokens=self._slice_max_tokens,
                    firewall_profile=self._firewall_profile,
                )
                if self._drop_quarantined and not sliced.is_clean:
                    continue
                content = sliced.markdown
                meta["safeslice_reduction_pct"] = sliced.reduction_pct
                meta["safeslice_quarantined_spans"] = sliced.quarantined_spans
            out.append(Document(page_content=content, metadata=meta))
        return out
