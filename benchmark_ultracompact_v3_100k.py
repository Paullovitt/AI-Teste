import gc, json, os, random, statistics, threading, time
from pathlib import Path
import psutil
from benchmark_escala_memoria import make_record
from dimensional_memory_ultracompact_v3 import UltraCompactDimensionalMemoryV3

BASE=Path(__file__).resolve().parent; N=100000
proc=psutil.Process(os.getpid())
def rss():return proc.memory_info().rss/(1024*1024)
def gen_records():
    for i in range(1,N+1):
        r=make_record(i); yield {'id':r['id'],'text':r['text'],'recurrence':r['recurrence']}
peak=[rss()]; stop=False
def mon():
    while not stop:
        peak[0]=max(peak[0],rss()); time.sleep(.02)
t=threading.Thread(target=mon,daemon=True); t.start()
m0=rss(); t0=time.perf_counter(); mem=UltraCompactDimensionalMemoryV3(BASE/'ultra_v3_docstore_100k.bin').fit(gen_records()); fit_s=time.perf_counter()-t0
gc.collect(); m1=rss(); stop=True; t.join(timeout=1)
idx=[1,10000,25000,50000,75000,90000,100000]; ex=[]
for i in idx:
    exp=make_record(i); q=f"Na máquina {exp['name']}, qual é o código de calibração, o intervalo de troca do filtro e o fluido especificado?"
    vals=[]
    for _ in range(10):
        t0=time.perf_counter(); hits=mem.search(q,k=3); vals.append((time.perf_counter()-t0)*1000)
    ok=bool(hits and hits[0]['id']==exp['id']); ex.append((statistics.mean(vals),ok)); print(i,round(statistics.mean(vals),4),'ms',ok,flush=True)
rng=random.Random(1); assoc=[]
for _ in range(100):
    i=rng.randint(1,N); exp=make_record(i); q=f"Qual registro usa o fluido {exp['fluid']} e troca o filtro a cada {exp['hours']} horas?"
    t0=time.perf_counter(); hits=mem.search(q,k=5); ms=(time.perf_counter()-t0)*1000
    assoc.append((ms,bool(hits and hits[0]['id']==exp['id']),any(h['id']==exp['id'] for h in hits)))
vals=[]
for _ in range(20):
    t0=time.perf_counter(); wi=mem.word_info('nebula',10); vals.append((time.perf_counter()-t0)*1000)
res={'n':N,'fit_s':round(fit_s,3),'rss_before_mb':round(m0,1),'rss_after_mb':round(m1,1),'rss_delta_mb':round(m1-m0,1),'rss_peak_build_mb':round(peak[0],1),'rss_peak_build_delta_mb':round(peak[0]-m0,1),'dimensions':mem.dimensions,'edges':mem.edge_count,'postings_ints':len(mem.post_flat),'docstore_mb':round((BASE/'ultra_v3_docstore_100k.bin').stat().st_size/1024/1024,3),'terms_blob_mb':round(mem.terms_path.stat().st_size/1024/1024,3),'exact_accuracy_pct':round(sum(ok for _,ok in ex)*100/len(ex),1),'exact_ms_avg':round(statistics.mean(ms for ms,_ in ex),4),'assoc_top1_pct':round(sum(x[1] for x in assoc),1),'assoc_top5_pct':round(sum(x[2] for x in assoc),1),'assoc_ms_avg':round(statistics.mean(x[0] for x in assoc),4),'word_info_ms_avg':round(statistics.mean(vals),4),'word_info_ms_min':round(min(vals),4)}
(BASE/'benchmark_ultracompact_v3_100k.json').write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(res,ensure_ascii=False,indent=2),flush=True)
