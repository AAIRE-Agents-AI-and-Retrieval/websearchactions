"""Selector interface and a dependency-free BM25 selector."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, List, Sequence, Set

_TOKEN = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> List[str]:
    return _TOKEN.findall(text.lower())


class Selector:
    """Ranks sites for queries. Subclasses set `name` and implement `rank`."""

    name = "selector"

    def index_domains(self, docs: Sequence[Dict[str, Any]]) -> None:
        """Remember each site's registrable domain for the leakage rule."""
        self._domain_of = {d["site_id"]: d.get("domain") for d in docs}
        self._sites_on: Dict[str, Set[str]] = {}
        for sid, dom in self._domain_of.items():
            if dom:
                self._sites_on.setdefault(dom, set()).add(sid)

    def excluded(self, query: Dict[str, Any]) -> Set[str]:
        """Sites a query must not retrieve: for a generated query, every site on the
        registrable domain of its source site (a domain can hold up to 3 core sites)."""
        src = query.get("source_site_id")
        if not src:
            return set()
        dom = getattr(self, "_domain_of", {}).get(src)
        return set(self._sites_on.get(dom, ())) | {src} if dom else {src}

    def rank(self, queries: Sequence[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
        """Return run rows {query_id, site_id, rank (1-based), score, selector}."""
        raise NotImplementedError


class BM25Selector(Selector):
    name = "bm25"

    def __init__(self, docs: Sequence[Dict[str, Any]], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.index_domains(docs)
        self.ids = [d["site_id"] for d in docs]
        self.tfs = [Counter(tokenize(d["text"])) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avgdl = (sum(self.lens) / len(self.lens)) if self.lens else 0.0
        self.postings: Dict[str, List[int]] = {}
        for i, tf in enumerate(self.tfs):
            for term in tf:
                self.postings.setdefault(term, []).append(i)
        n = len(self.ids)
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}

    def score(self, query: str) -> Dict[int, float]:
        scores: Dict[int, float] = {}
        for term in set(tokenize(query)):
            for i in self.postings.get(term, ()):
                tf = self.tfs[i][term]
                norm = 1 - self.b + self.b * self.lens[i] / self.avgdl
                scores[i] = scores.get(i, 0.0) + self.idf[term] * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return scores

    def rank(self, queries, k):
        rows = []
        for q in queries:
            scores = self.score(q["text"])
            skip = self.excluded(q)
            ranked = sorted(scores.items(), key=lambda kv: (-kv[1], self.ids[kv[0]]))
            top = [kv for kv in ranked if self.ids[kv[0]] not in skip][:k]
            for r, (i, s) in enumerate(top, 1):
                rows.append(
                    {"query_id": q["query_id"], "site_id": self.ids[i], "rank": r,
                     "score": round(s, 6), "selector": self.name}
                )
        return rows
