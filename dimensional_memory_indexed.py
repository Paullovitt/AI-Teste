from collections import defaultdict
from dimensional_memory import DimensionalMemory, tokens


class IndexedDimensionalMemory(DimensionalMemory):
    """Memória dimensional com índice invertido das dimensões esparsas."""
    def fit(self, records):
        super().fit(records)
        self.postings = defaultdict(list)
        for idx, r in enumerate(self.records):
            for t in set(r['tokens']):
                self.postings[t].append(idx)
        return self

    def _candidate_indices(self, query, max_candidates=5000):
        qts = [t for t in tokens(query) if t in self.postings]
        if not qts:
            return range(len(self.records))
        ranked = sorted(set(qts), key=lambda t: len(self.postings[t]))

        # Se a dimensão mais rara já identifica um pequeno grupo, ela é suficiente.
        rarest = ranked[0]
        if len(self.postings[rarest]) <= 64:
            return list(self.postings[rarest])

        # Caso contrário, intersecta dimensões discriminantes antes de ampliar.
        current = set(self.postings[rarest])
        for t in ranked[1:]:
            p = self.postings[t]
            if len(p) > max_candidates * 20:
                continue
            inter = current.intersection(p)
            if inter:
                current = inter
            if 1 <= len(current) <= 64:
                return list(current)

        if current and len(current) <= max_candidates:
            return list(current)

        # Fallback: união limitada das dimensões mais raras.
        chosen=[]; seen=set()
        for t in ranked:
            for idx in self.postings[t]:
                if idx not in seen:
                    seen.add(idx); chosen.append(idx)
                    if len(chosen) >= max_candidates:
                        return chosen
        return chosen or range(len(self.records))

    def search(self, query, k=4, max_candidates=5000):
        import math
        qts=tokens(query); qv=self._vector(qts); scored=[]
        max_rec=max((r['recurrence'] for r in self.records),default=1)
        for idx in self._candidate_indices(query, max_candidates=max_candidates):
            r=self.records[idx]; rv=self.vectors[idx]
            cos=self._cos(qv,rv); rel=self.relation_score(qts,r['tokens'])
            rec=math.log1p(r['recurrence'])/math.log1p(max_rec) if max_rec>0 else 0
            score=.78*cos+.17*rel+.05*rec
            scored.append({'id':r['id'],'text':r['text'],'recurrence':r['recurrence'],'cosine':round(cos,4),'relation':round(rel,4),'score':round(score,4)})
        return sorted(scored,key=lambda x:x['score'],reverse=True)[:k]
