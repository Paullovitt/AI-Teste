import json, statistics, time
from pathlib import Path
from benchmark_escala_memoria import make_record, rss_mb
from dimensional_memory_indexed import IndexedDimensionalMemory

BASE=Path(__file__).resolve().parent
N=100000
records=[make_record(i) for i in range(1,N+1)]
fit_records=[{'id':r['id'],'text':r['text'],'recurrence':r['recurrence']} for r in records]
m0=rss_mb(); t0=time.perf_counter(); mem=IndexedDimensionalMemory().fit(fit_records); fit_s=time.perf_counter()-t0; m1=rss_mb()
indices=[1,10000,25000,40000,50000,60000,75000,90000,99999,100000]
rows=[]
for i in indices:
    exp=records[i-1]; q=f"Na máquina {exp['name']}, qual é o código de calibração, o intervalo de troca do filtro e o fluido especificado?"
    t0=time.perf_counter(); hits=mem.search(q,k=3); ms=(time.perf_counter()-t0)*1000
    ok=bool(hits and hits[0]['id']==exp['id'])
    rows.append({'i':i,'ms':round(ms,4),'ok':ok,'top_ids':[h['id'] for h in hits]})
    print(i,round(ms,3),'ms',ok,flush=True)
res={'n':N,'fit_s':round(fit_s,3),'rss_before_mb':round(m0,1),'rss_after_mb':round(m1,1),'rss_delta_mb':round(m1-m0,1),'dimensions':len(mem.vocab),'postings_terms':len(mem.postings),'accuracy_pct':round(sum(r['ok'] for r in rows)*100/len(rows),1),'search_ms_avg':round(statistics.mean(r['ms'] for r in rows),4),'search_ms_p50':round(statistics.median(r['ms'] for r in rows),4),'search_ms_max':round(max(r['ms'] for r in rows),4),'rows':rows}
(BASE/'benchmark_indexado_100000.json').write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in res.items() if k!='rows'},ensure_ascii=False,indent=2))
