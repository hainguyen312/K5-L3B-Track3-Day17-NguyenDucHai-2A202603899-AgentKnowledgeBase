"""Part 6 — GraphRAG: answer by walking the knowledge graph, not by ranking chunks.

    seeds     entities/symbols named in the question  +  pages BM25 likes best
    expand    breadth-first walk up to `hops`, skipping structural edges and hub nodes
    textualize  typed facts  "head -[REL]-> tail  (source; evidence)"  + best chunk per reached page

Global/community summaries (Edge et al., 2024) are a stretch goal; this is the *local* variant.

    python -m kb.graph_rag "Can I use the 3D view together with map mode?"
    python -m kb.graph_rag --related "map mode"
"""
from __future__ import annotations

import argparse
import re
from collections import deque
from functools import lru_cache

from . import llm
from .flat_rag import generate
from .graph_build import canon, load
from .retriever import get_retriever, tokenize

SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}   # structural: they connect everything to everything
HUB_DEGREE = 40                                        # do not expand *through* nodes busier than this
MAX_FACTS = 40
MAX_PAGES = 6


@lru_cache(maxsize=1)
def graph():
    return load()


def _label(g, n: str) -> str:
    return g.nodes[n].get("label", n)


# --------------------------------------------------------------------------- seeds
def seeds(question: str, g=None, k_pages: int = 3) -> list[str]:
    """Return seed node ids for the question, most specific first, no duplicates:
      1. every Symbol / Entity node whose canonical label occurs in the question
         (match whole words; for single-word labels require length >= 4 to avoid noise),
      2. the pages of the top-`k_pages` BM25 chunks for the question ("page:<slug>").
    """
    g = g if g is not None else graph()
    text = " " + re.sub(r"[^a-z0-9.]+", " ", canon(question).replace("()", "")) + " "
    found: list[str] = []
    taken: list[tuple[int, int]] = []          # character spans already claimed by a longer label
    for n, label in _labels(g):
        if len(label) < 4 and " " not in label:
            continue
        start = text.find(f" {label} ")
        while start != -1:
            span = (start + 1, start + 1 + len(label))
            if not any(a <= span[0] and span[1] <= b for a, b in taken):
                found.append(n)
                taken.append(span)
                break
            start = text.find(f" {label} ", start + 1)
    out = list(dict.fromkeys(found))
    for c in get_retriever().search(question, k_pages * 2):
        pid = f"page:{c['slug']}"
        if pid in g and pid not in out:
            out.append(pid)
            k_pages -= 1
            if k_pages == 0:
                break
    return out


_LABEL_CACHE: dict[int, list[tuple[str, str]]] = {}


def _labels(g) -> list[tuple[str, str]]:
    """(node, normalised label) for Symbol/Entity nodes, longest label first."""
    key = id(g)
    if key not in _LABEL_CACHE:
        rows = []
        for n, d in g.nodes(data=True):
            if d.get("type") in ("Page", "Section"):
                continue
            label = re.sub(r"[^a-z0-9.]+", " ", canon(d.get("label", ""))).strip()
            if label:
                rows.append((n, label))
        rows.sort(key=lambda r: (-len(r[1]), r[0]))
        _LABEL_CACHE[key] = rows
    return _LABEL_CACHE[key]


# --------------------------------------------------------------------------- expand
def expand(g, start: list[str], hops: int = 2) -> tuple[set[str], list[tuple]]:
    """Breadth-first walk from the seeds over edges in BOTH directions (g.out_edges and
    g.in_edges), up to `hops` steps. Ignore edges whose relation is in SKIP_RELATIONS.
    A node with total degree > HUB_DEGREE may be reached but is not expanded further
    (seeds are always expanded). Returns (visited nodes, list of traversed edges as
    (u, v, data) tuples, each edge once)."""
    start = [s for s in dict.fromkeys(start) if s in g]
    seed_set = set(start)
    visited = set(start)
    edges: list[tuple] = []
    seen_edges: set = set()
    frontier = deque((s, 0) for s in start)
    while frontier:
        n, depth = frontier.popleft()
        if depth >= hops:
            continue
        if n not in seed_set and g.degree(n) > HUB_DEGREE:
            continue                                   # hub: reachable, but do not walk through it
        for u, v, k, d in list(g.out_edges(n, keys=True, data=True)) + list(g.in_edges(n, keys=True, data=True)):
            if d.get("relation") in SKIP_RELATIONS:
                continue
            if (u, v, k) not in seen_edges:
                seen_edges.add((u, v, k))
                edges.append((u, v, d))
            other = v if u == n else u
            if other not in visited:
                visited.add(other)
                frontier.append((other, depth + 1))
    return visited, edges


# --------------------------------------------------------------------------- textualize
def _edge_score(d: dict, question_tokens: set[str], g, u, v) -> float:
    """Prefer semantic (llm) edges and edges whose endpoints share words with the question."""
    words = set(tokenize(_label(g, u) + " " + _label(g, v)))
    return {"llm": 3.0, "derived": 1.0}.get(d.get("layer"), 0.5) + len(words & question_tokens)


def textualize(g, question: str, nodes: set[str], edges: list[tuple]) -> tuple[str, list[str]]:
    """Turn the subgraph into LLM context. Returns (context text, page slugs used).

    * Facts: keep llm-layer and RELATED/LINKS_TO/MENTIONS edges, rank them with _edge_score,
      keep the top MAX_FACTS, one line each:
          Chart.layout -[REQUIRES]-> chart.load   [graph-nexus-api-chart-layout] "evidence..."
      (llm edges carry an evidence quote; other edges just the source slug).
    * Passages: for the reached pages (page:<slug> nodes), rank them by how many kept facts
      cite them, keep MAX_PAGES, and add the best BM25 chunk *from that page* for the question.
      Format passages as "[slug] text" so generate() can cite them.
    """
    qtok = set(tokenize(question))
    keep = [(u, v, d) for u, v, d in edges
            if d.get("layer") == "llm" or d.get("relation") in ("RELATED", "LINKS_TO", "MENTIONS")]
    keep.sort(key=lambda e: -_edge_score(e[2], qtok, g, e[0], e[1]))
    facts, cite_count, seen = [], {}, set()
    for u, v, d in keep:
        line_key = (u, d.get("relation"), v)
        if line_key in seen:
            continue
        seen.add(line_key)
        src = d.get("source", "")
        if d.get("relation") in ("RELATED", "LINKS_TO", "MENTIONS"):
            # structural-ish edges: cite the page endpoint(s)
            cited = [x[5:] for x in (u, v) if x.startswith("page:")]
        else:
            cited = [src] if src else []
        line = f"{_label(g, u)} -[{d.get('relation')}]-> {_label(g, v)}   [{', '.join(cited) or src}]"
        if d.get("evidence"):
            line += f' "{d["evidence"]}"'
        facts.append(line)
        for s in cited:
            cite_count[s] = cite_count.get(s, 0) + (3 if d.get("layer") == "llm" else 1)
        if len(facts) >= MAX_FACTS:
            break
    reached = {n[5:] for n in nodes if n.startswith("page:")}
    ranked = sorted(reached, key=lambda s: (-cite_count.get(s, 0), s))[:MAX_PAGES]
    passages = []
    retr = get_retriever()
    scores = retr.bm25.scores(tokenize(question))
    for slug in ranked:
        idx = [i for i, c in enumerate(retr.chunks) if c["slug"] == slug]
        if not idx:
            continue
        best = max(idx, key=lambda i: scores[i])
        passages.append(f"[{slug}] {retr.chunks[best]['text']}")
    context = "Graph facts:\n" + ("\n".join(facts) or "(none)")
    if passages:
        context += "\n\nPassages:\n" + "\n\n".join(passages)
    return context, ranked


# --------------------------------------------------------------------------- answer
def answer(question: str, hops: int = 2, hybrid: bool = False) -> dict:
    """GraphRAG answer. hybrid=True also appends the flat-RAG top-4 chunks (graph + text)."""
    g = graph()
    start = seeds(question, g)
    nodes, edges = expand(g, start, hops)
    context, pages = textualize(g, question, nodes, edges)
    if hybrid:
        extra = [c for c in get_retriever().search(question, 4) if c["slug"] not in pages]
        context += "\n\n" + "\n\n".join(f"[{c['slug']}] {c['text']}" for c in extra)
        pages += list(dict.fromkeys(c["slug"] for c in extra))
    return {"answer": generate(question, context), "pages": pages, "seeds": start[:10],
            "subgraph": {"nodes": len(nodes), "edges": len(edges)},
            "context_tokens": llm.approx_tokens(context)}


def related(entity: str, g=None) -> list[str]:
    """Every semantic (llm-layer) edge touching an entity, for exploration in class."""
    g = g or graph()
    key = canon(entity)
    nodes = [n for n, d in g.nodes(data=True) if canon(d.get("label", "")) == key]
    out = []
    for n in nodes:
        for u, v, d in list(g.out_edges(n, data=True)) + list(g.in_edges(n, data=True)):
            if d.get("layer") == "llm":
                out.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}  [{d['source']}]")
    return sorted(set(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--related")
    ap.add_argument("--hybrid", action="store_true")
    args = ap.parse_args()
    if args.related:
        print("\n".join(related(args.related)) or "(no semantic edges: did you build with the LLM layer?)")
    else:
        q = " ".join(args.question) or "Can I use the 3D view together with map mode?"
        out = answer(q, hybrid=args.hybrid)
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]))
        print("seeds:", out["seeds"], "| subgraph:", out["subgraph"])
