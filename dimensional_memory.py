import math, re, unicodedata, json
from collections import Counter
from pathlib import Path

TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
def norm(s):
    s = unicodedata.normalize("NFKD", s.casefold())
    return "".join(c for c in s if not unicodedata.combining(c))
def tokens(text):
    return [norm(x) for x in TOKEN_RE.findall(text or "") if x]

class DimensionalMemory:
    def __init__(self):
        self.records=[]; self.vocab={}; self.df=Counter(); self.idf={}; self.edges=Counter(); self.freq=Counter(); self.vectors=[]
    def fit(self, records):
        self.records=[]; self.vocab={}; self.df=Counter(); self.edges=Counter(); self.freq=Counter()
        for idx,r in enumerate(records):
            text=r["text"]; recurrence=int(r.get("recurrence",1)); ts=tokens(text)
            self.records.append({"id":r.get("id",idx+1),"text":text,"recurrence":recurrence,"tokens":ts})
            self.df.update(set(ts))
            for t in ts: self.freq[t]+=recurrence
            for a,b in zip(ts,ts[1:]): self.edges[(a,b)]+=recurrence
        for i,t in enumerate(sorted(self.df)): self.vocab[t]=i
        n=max(1,len(self.records)); self.idf={t:math.log((1+n)/(1+d))+1 for t,d in self.df.items()}
        self.vectors=[self._vector(r["tokens"]) for r in self.records]
        return self
    def _vector(self,ts):
        tf=Counter(t for t in ts if t in self.vocab)
        if not tf: return {}
        v={self.vocab[t]:c*self.idf[t] for t,c in tf.items()}; n=math.sqrt(sum(x*x for x in v.values())) or 1.0
        return {d:x/n for d,x in v.items()}
    @staticmethod
    def _cos(a,b):
        if len(a)>len(b): a,b=b,a
        return sum(x*b.get(d,0.0) for d,x in a.items())
    def relation_score(self,qts,rts):
        if not qts or not rts:return 0.0
        total=0.0; seen=set()
        for q in set(qts):
            for r in set(rts):
                if q==r: continue
                c=self.edges.get((q,r),0)+self.edges.get((r,q),0)
                if c and (q,r) not in seen:
                    total+=math.log1p(c); seen.add((q,r))
        return total/(1.0+len(set(qts))*len(set(rts)))
    def search(self,query,k=4):
        qts=tokens(query); qv=self._vector(qts); scored=[]; max_rec=max((r['recurrence'] for r in self.records),default=1)
        for r,rv in zip(self.records,self.vectors):
            cos=self._cos(qv,rv); rel=self.relation_score(qts,r['tokens']); rec=math.log1p(r['recurrence'])/math.log1p(max_rec) if max_rec>0 else 0
            score=.78*cos+.17*rel+.05*rec
            scored.append({"id":r['id'],"text":r['text'],"recurrence":r['recurrence'],"cosine":round(cos,4),"relation":round(rel,4),"score":round(score,4)})
        return sorted(scored,key=lambda x:x['score'],reverse=True)[:k]
    def word_info(self,word,top=15):
        w=norm(word); after=[(b,c) for (a,b),c in self.edges.items() if a==w]; before=[(a,c) for (a,b),c in self.edges.items() if b==w]
        after.sort(key=lambda x:x[1],reverse=True); before.sort(key=lambda x:x[1],reverse=True)
        return {"word":w,"dimension":self.vocab.get(w),"frequency":self.freq.get(w,0),"before":before[:top],"after":after[:top]}
    def save(self,path):
        data={"description":"Memoria dimensional esparsa: dimensoes=termos; vetores TF-IDF; arestas direcionadas preservam recorrencia.","dimensions":len(self.vocab),"vocabulary":self.vocab,"frequencies":dict(self.freq),"directed_edges":[{"from":a,"to":b,"count":c} for (a,b),c in self.edges.items()],"records":[{"id":r['id'],"text":r['text'],"recurrence":r['recurrence'],"vector":self.vectors[i]} for i,r in enumerate(self.records)]}
        Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
