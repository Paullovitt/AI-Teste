import math, os, re, unicodedata
from array import array
from collections import defaultdict
from pathlib import Path

TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)

def norm(s):
    s = unicodedata.normalize("NFKD", s.casefold())
    return "".join(c for c in s if not unicodedata.combining(c))

def tokens(text):
    return [norm(x) for x in TOKEN_RE.findall(text or "") if x]

class CompactDimensionalMemory:
    """Memória dimensional compacta.

    - dimensão = termo normalizado
    - postings esparsos em array('I')
    - frequência por termo em array('Q')
    - arestas dirigidas compactadas em uma chave inteira de 64 bits
    - texto fora da RAM em docstore binário; RAM guarda apenas offsets/tamanhos
    """
    def __init__(self, docstore_path):
        self.docstore_path = Path(docstore_path)
        self.vocab = {}                 # termo -> id inteiro
        self.terms = []                 # id -> termo
        self.postings = []              # term_id -> array('I') docs
        self.freq = array('Q')          # frequência ponderada por recorrência
        self.edges = {}                 # packed(src,dst) -> count
        self.offsets = array('Q')
        self.lengths = array('I')
        self.recurrence = bytearray()
        self.ids = []
        self._fh = None

    @staticmethod
    def _pack(a,b):
        return (a << 32) | b

    def _term_id(self, term):
        tid = self.vocab.get(term)
        if tid is not None:
            return tid
        tid = len(self.terms)
        self.vocab[term] = tid
        self.terms.append(term)
        self.postings.append(array('I'))
        self.freq.append(0)
        return tid

    def fit(self, records):
        self.docstore_path.parent.mkdir(parents=True, exist_ok=True)
        with self.docstore_path.open('wb') as f:
            for doc, r in enumerate(records):
                text = str(r['text'])
                rec = max(1, min(255, int(r.get('recurrence',1))))
                raw = text.encode('utf-8')
                self.offsets.append(f.tell()); self.lengths.append(len(raw)); f.write(raw)
                self.ids.append(str(r.get('id', doc+1)))
                self.recurrence.append(rec)

                ts = tokens(text)
                tids = [self._term_id(t) for t in ts]
                # postings: uma ocorrência por documento
                for tid in set(tids):
                    self.postings[tid].append(doc)
                for tid in tids:
                    self.freq[tid] += rec
                for a,b in zip(tids,tids[1:]):
                    key = self._pack(a,b)
                    self.edges[key] = self.edges.get(key,0) + rec
        self._fh = self.docstore_path.open('rb')
        return self

    def close(self):
        if self._fh:
            self._fh.close(); self._fh=None

    def _text(self, doc):
        if self._fh is None:
            self._fh = self.docstore_path.open('rb')
        self._fh.seek(self.offsets[doc])
        return self._fh.read(self.lengths[doc]).decode('utf-8','replace')

    @staticmethod
    def _contains_sorted(a, x):
        lo=0; hi=len(a)
        while lo<hi:
            mid=(lo+hi)//2
            v=a[mid]
            if v < x: lo=mid+1
            else: hi=mid
        return lo < len(a) and a[lo] == x

    def search(self, query, k=4, candidate_floor=512):
        qts=tokens(query)
        qids=[]
        seen=set()
        for t in qts:
            tid=self.vocab.get(t)
            if tid is not None and tid not in seen:
                qids.append(tid); seen.add(tid)
        if not qids: return []
        qids.sort(key=lambda tid: len(self.postings[tid]))
        rare=qids[0]; rp=self.postings[rare]
        if len(rp) <= max(64,k*16):
            cand=list(rp)
        else:
            cs=set()
            for tid in qids:
                cs.update(self.postings[tid])
                if len(cs) >= candidate_floor: break
            cand=list(cs)
        n=max(1,len(self.ids))
        scores=[]
        # binary TF-IDF overlap: evita manter um vetor Python para cada documento
        for doc in cand:
            s=0.0; matched=0
            for tid in qids:
                p=self.postings[tid]
                if self._contains_sorted(p,doc):
                    idf=math.log((1+n)/(1+len(p)))+1.0
                    s += idf*idf; matched += 1
            if matched:
                rec=self.recurrence[doc]
                s += 0.02*math.log1p(rec)
                scores.append((s,doc))
        scores.sort(reverse=True)
        out=[]
        for s,doc in scores[:k]:
            out.append({'id':self.ids[doc], 'text':self._text(doc), 'recurrence':self.recurrence[doc], 'score':round(s,4)})
        return out

    def word_info(self, word, top=15):
        w=norm(word); wid=self.vocab.get(w)
        if wid is None: return {'word':w,'dimension':None,'frequency':0,'before':[],'after':[]}
        before=[]; after=[]
        for key,c in self.edges.items():
            a=key>>32; b=key & 0xffffffff
            if a==wid: after.append((self.terms[b],c))
            if b==wid: before.append((self.terms[a],c))
        before.sort(key=lambda x:x[1],reverse=True); after.sort(key=lambda x:x[1],reverse=True)
        return {'word':w,'dimension':wid,'frequency':int(self.freq[wid]),'before':before[:top],'after':after[:top]}
