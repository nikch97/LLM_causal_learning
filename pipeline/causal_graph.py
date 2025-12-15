from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple


class GraphValidationError(ValueError):
    pass


Edge = Tuple[str, str]


def _normalize_nodes(nodes: Sequence[Any]) -> List[str]:
    out: List[str] = []
    for n in nodes:
        if not isinstance(n, str) or not n.strip():
            raise GraphValidationError(f"Invalid node value: {n!r} (expected non-empty string)")
        out.append(n)
    # keep order, ensure unique
    seen: Set[str] = set()
    deduped: List[str] = []
    for n in out:
        if n not in seen:
            seen.add(n)
            deduped.append(n)
    return deduped


def _normalize_edges(edges: Sequence[Any]) -> List[Edge]:
    out: List[Edge] = []
    for e in edges:
        if isinstance(e, (list, tuple)) and len(e) == 2:
            src, dst = e
        elif isinstance(e, dict) and "source" in e and "target" in e:
            src, dst = e["source"], e["target"]
        else:
            raise GraphValidationError(
                "Invalid edge value; expected [source, target] or {source, target}: "
                f"{e!r}"
            )
        if not isinstance(src, str) or not src.strip() or not isinstance(dst, str) or not dst.strip():
            raise GraphValidationError(f"Invalid edge endpoints: {e!r} (expected strings)")
        out.append((src, dst))
    return out


@dataclass(frozen=True)
class CausalGraph:
    nodes: Tuple[str, ...]
    edges: Tuple[Edge, ...]

    def __post_init__(self) -> None:
        node_set = set(self.nodes)
        for src, dst in self.edges:
            if src not in node_set or dst not in node_set:
                raise GraphValidationError(
                    f"Edge ({src!r} -> {dst!r}) references unknown node."
                )
            if src == dst:
                raise GraphValidationError(f"Self-loop detected at node {src!r}.")

    @property
    def _parents_map(self) -> Dict[str, List[str]]:
        parents: Dict[str, List[str]] = {n: [] for n in self.nodes}
        for src, dst in self.edges:
            parents[dst].append(src)
        for n in parents:
            parents[n].sort()
        return parents

    @property
    def _children_map(self) -> Dict[str, List[str]]:
        children: Dict[str, List[str]] = {n: [] for n in self.nodes}
        for src, dst in self.edges:
            children[src].append(dst)
        for n in children:
            children[n].sort()
        return children

    def parents(self, node: str) -> List[str]:
        self._ensure_node(node)
        return list(self._parents_map[node])

    def children(self, node: str) -> List[str]:
        self._ensure_node(node)
        return list(self._children_map[node])

    def topological_sort(self) -> List[str]:
        """Kahn's algorithm. Raises GraphValidationError if cycles exist."""
        children = {n: list(v) for n, v in self._children_map.items()}
        indeg: Dict[str, int] = {n: 0 for n in self.nodes}
        for src, dst in self.edges:
            indeg[dst] += 1

        queue: List[str] = [n for n in self.nodes if indeg[n] == 0]
        queue.sort()

        order: List[str] = []
        while queue:
            n = queue.pop(0)
            order.append(n)
            for ch in children[n]:
                indeg[ch] -= 1
                if indeg[ch] == 0:
                    queue.append(ch)
            queue.sort()

        if len(order) != len(self.nodes):
            remaining = [n for n in self.nodes if n not in set(order)]
            remaining.sort()
            raise GraphValidationError(
                "Causal graph must be a DAG, but a cycle was detected. "
                f"Nodes involved (at least): {remaining}"
            )
        return order

    def validate_is_dag(self) -> None:
        _ = self.topological_sort()

    def causal_context(self, node: str, *, max_parents: int = 8, max_children: int = 8) -> str:
        """Compact parents → node → children string."""
        self._ensure_node(node)
        parents = self.parents(node)
        children = self.children(node)

        def _clip(items: List[str], k: int) -> str:
            if len(items) <= k:
                return ", ".join(items) if items else "(none)"
            return ", ".join(items[:k]) + f" … (+{len(items) - k} more)"

        return (
            f"{_clip(parents, max_parents)} → {node} → {_clip(children, max_children)}"
        )

    def compact_context(self) -> str:
        """Multi-line causal context in topological order."""
        order = self.topological_sort()
        lines = [self.causal_context(n) for n in order]
        return "\n".join(lines)

    def _ensure_node(self, node: str) -> None:
        if node not in set(self.nodes):
            raise KeyError(f"Unknown node: {node!r}")


def load_causal_graph(path: str | Path) -> CausalGraph:
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))

    if not isinstance(data, dict):
        raise GraphValidationError("Graph JSON must be an object with 'nodes' and 'edges'.")
    if "nodes" not in data or "edges" not in data:
        raise GraphValidationError("Graph JSON must contain 'nodes' and 'edges'.")

    nodes = _normalize_nodes(data["nodes"])
    edges = _normalize_edges(data["edges"])

    g = CausalGraph(nodes=tuple(nodes), edges=tuple(edges))
    g.validate_is_dag()
    return g
