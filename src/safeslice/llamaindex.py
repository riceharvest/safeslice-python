"""LlamaIndex BaseNodePostprocessor adapter for SafeSlice (/v1/rerank)."""
from __future__ import annotations

from typing import Any, List, Optional

from .client import DEFAULT_BASE_URL, DEFAULT_MODEL, SafeSliceClient

try:
    from llama_index.core.postprocessor.types import BaseNodePostprocessor
    from llama_index.core.schema import NodeWithScore, QueryBundle

    _HAS_LLAMAINDEX = True
except ImportError:  # pragma: no cover - fallback when llama-index-core is not installed
    _HAS_LLAMAINDEX = False

    class BaseNodePostprocessor:  # type: ignore[no-redef]
        def postprocess_nodes(self, nodes: List[Any], query_bundle: Any = None, query_str: Optional[str] = None) -> List[Any]:
            if query_bundle is None and query_str is not None:
                query_bundle = QueryBundle(query_str=query_str)
            return self._postprocess_nodes(nodes, query_bundle)

    class QueryBundle:  # type: ignore[no-redef]
        def __init__(self, query_str: str) -> None:
            self.query_str = query_str

    class NodeWithScore:  # type: ignore[no-redef]
        def __init__(self, node: Any, score: float | None = None) -> None:
            self.node = node
            self.score = score


class SafeSliceNodePostprocessor(BaseNodePostprocessor):
    """Rerank LlamaIndex nodes with SafeSlice and filter prompt-injected passages."""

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
        client: SafeSliceClient | None = None,
    ) -> None:
        if _HAS_LLAMAINDEX:
            super().__init__()
        self._client = client or SafeSliceClient(api_key=api_key, base_url=base_url)
        self._model = model
        self._top_n = top_n
        self._firewall_profile = firewall_profile
        self._drop_quarantined = drop_quarantined
        self._hybrid_bm25 = hybrid_bm25

    def _extract_node_text(self, nws: Any) -> str:
        node = getattr(nws, "node", nws)
        if hasattr(node, "get_content"):
            return str(node.get_content())
        return str(getattr(node, "text", ""))

    def _postprocess_nodes(
        self,
        nodes: List[NodeWithScore],
        query_bundle: Optional[QueryBundle] = None,
    ) -> List[NodeWithScore]:
        if not nodes:
            return []
        if query_bundle is None or not getattr(query_bundle, "query_str", "").strip():
            raise ValueError("query_bundle with a non-empty query_str is required.")
        texts = [self._extract_node_text(n) for n in nodes]
        ranked = self._client.rerank(
            query=query_bundle.query_str,
            documents=texts,
            model=self._model,
            top_n=min(self._top_n, len(nodes)),
            return_documents=False,
            firewall_profile=self._firewall_profile,
            hybrid_bm25=self._hybrid_bm25,
        )
        selected = ranked.clean_results if self._drop_quarantined else ranked.results
        out: List[NodeWithScore] = []
        for item in selected:
            src = nodes[item.index]
            node = getattr(src, "node", src)
            meta = getattr(node, "metadata", None)
            if isinstance(meta, dict):
                meta["safeslice_injection_risk"] = item.injection_risk
                meta["safeslice_quarantined"] = item.quarantined
                meta["safeslice_smuggling_flags"] = list(item.smuggling_flags)
            out.append(NodeWithScore(node=node, score=item.relevance_score))
        return out
