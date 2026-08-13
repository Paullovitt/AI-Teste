import gc, json, os, statistics, time
import psutil
from pathlib import Path
from benchmark_escala_memoria import make_record
from dimensional_memory_indexed import IndexedDimensionalMemory

BASE=Path(__file__).resolve().parent
N=100000
proc=psutil.Process(os.getpid())
def rss(): return proc.memory_info().rss/(1024*1024)
def gen_records():
    for i in range(1,N+1):
        r=make_record(i)
        yield {'id':r['id'],'text':r['text'],'recurrence':r['recurrence']}

m0=rss(); t0=time.perf_counter(); mem=IndexedDimensionalMemory().fit(gen_records()); fit_s=time.perf_counter()-t0; gc.collect(); m1=rss()
idx=[1,10000,25000,50000,75000,90000,100000]; vals=[]
for i in idx:
    exp=make_record(i); q=f"Na máquina {exp['name']}, qual é o código de calibração, o intervalo de troca do filtro e o fluido especificado?"
    ts=[]
    for _ in range(5):
        t=time.perf_counter(); hits=mem.search(q,k=3); ts.append((time.perf_counter()-t)*1000)
    ok=bool(hits and hits[0]['id']==exp['id']); vals.append({'i':i,'ms_avg':statistics.mean(ts),'ok':ok})
    print(i,round(statistics.mean(ts),3),'ms',ok,flush=True)
res={'n':N,'fit_s':round(fit_s,3),'rss_before_mb':round(m0,1),'rss_after_mb':round(m1,1),'rss_delta_mb':round(m1-m0,1),'dimensions':len(mem.vocab),'edges':len(mem.edges),'search_accuracy_pct':round(sum(x['ok'] for x in vals)*100/len(vals),1),'search_ms_avg':round(statistics.mean(x['ms_avg'] for x in vals),3),'searches':vals}
(BASE/'benchmark_ram_current_100k.json').write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in res.items() if k!='searches'},ensure_ascii=False,indent=2),flush=True)
