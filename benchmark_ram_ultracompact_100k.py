import gc, json, os, random, statistics, threading, time
from pathlib import Path
import psutil
from benchmark_escala_memoria import make_record, clean_output
from dimensional_memory_ultracompact import UltraCompactDimensionalMemory
from benchmark_llm import run

BASE=Path(__file__).resolve().parent; N=100000
proc=psutil.Process(os.getpid())
def rss(): return proc.memory_info().rss/(1024*1024)
def gen_records():
    for i in range(1,N+1):
        r=make_record(i); yield {'id':r['id'],'text':r['text'],'recurrence':r['recurrence']}

peak=[rss()]; stop=False
def mon():
    while not stop:
        peak[0]=max(peak[0],rss()); time.sleep(.02)
t=threading.Thread(target=mon,daemon=True); t.start()
m0=rss(); t0=time.perf_counter(); mem=UltraCompactDimensionalMemory(BASE/'ultra_docstore_100k.bin').fit(gen_records()); fit_s=time.perf_counter()-t0
gc.collect(); m1=rss(); stop=True; t.join(timeout=1)

# consultas com identificador exato
idx=[1,10000,25000,50000,75000,90000,100000]; exact=[]
for i in idx:
    exp=make_record(i); q=f"Na máquina {exp['name']}, qual é o código de calibração, o intervalo de troca do filtro e o fluido especificado?"
    vals=[]
    for _ in range(7):
        t0=time.perf_counter(); hits=mem.search(q,k=3); vals.append((time.perf_counter()-t0)*1000)
    ok=bool(hits and hits[0]['id']==exp['id']); exact.append({'i':i,'avg_ms':statistics.mean(vals),'min_ms':min(vals),'ok':ok})
    print('EXACT',i,round(statistics.mean(vals),4),'ms',ok,flush=True)

# consultas mais difíceis, sem o nome da máquina: horas+fluido; mede capacidade associativa
rng=random.Random(20260813); assoc=[]
for n in range(100):
    i=rng.randint(1,N); exp=make_record(i)
    q=f"Qual registro usa o fluido {exp['fluid']} e troca o filtro a cada {exp['hours']} horas?"
    t0=time.perf_counter(); hits=mem.search(q,k=5); ms=(time.perf_counter()-t0)*1000
    ok=any(h['id']==exp['id'] for h in hits)
    top1=bool(hits and hits[0]['id']==exp['id'])
    assoc.append({'i':i,'ms':ms,'top1':top1,'top5':ok})
print('ASSOC top1',sum(x['top1'] for x in assoc),'top5',sum(x['top5'] for x in assoc),'avg_ms',statistics.mean(x['ms'] for x in assoc),flush=True)

# grafo antes/depois
t0=time.perf_counter(); wi=mem.word_info('nebula',top=10); wi_ms=(time.perf_counter()-t0)*1000

# 3 gerações reais com recuperação ultracompacta
llm=[]
for i in [1,50000,100000]:
    exp=make_record(i); q=f"Na máquina {exp['name']}, informe exatamente código, horas de troca do filtro e fluido."
    t0=time.perf_counter(); hits=mem.search(q,k=3); ret=(time.perf_counter()-t0)*1000
    context='\n'.join('- '+h['text'] for h in hits)
    prompt=("/no_think Responda em português do Brasil em uma frase curta. Use somente a MEMÓRIA RECUPERADA e copie exatamente código, horas e fluido.\n\nMEMÓRIA RECUPERADA:\n"+context+"\n\nPERGUNTA:\n"+q)
    rr=run(prompt,n_predict=80,ctx=4096,seed=2026+i); ans=clean_output(rr.get('output',''))
    fields=[exp['code'],exp['hours'],exp['fluid']]; ok=all(x.casefold() in ans.casefold() for x in fields)
    llm.append({'i':i,'retrieval_ms':ret,'correct':ok,'generation_tps':rr.get('generation_tps'),'elapsed_s':rr.get('elapsed_s'),'vram_peak_mb':rr.get('vram_peak_mb'),'answer':ans})
    print('LLM',i,ok,round(ret,4),'ms',rr.get('generation_tps'),'t/s',flush=True)

res={'n':N,'fit_s':round(fit_s,3),'rss_before_mb':round(m0,1),'rss_after_mb':round(m1,1),'rss_delta_mb':round(m1-m0,1),'rss_peak_build_mb':round(peak[0],1),'rss_peak_build_delta_mb':round(peak[0]-m0,1),'dimensions':len(mem.vocab),'edges':mem.edge_count,'postings_ints':len(mem.post_flat),'docstore_mb':round((BASE/'ultra_docstore_100k.bin').stat().st_size/1024/1024,3),'exact_accuracy_pct':round(sum(x['ok'] for x in exact)*100/len(exact),1),'exact_search_ms_avg':round(statistics.mean(x['avg_ms'] for x in exact),4),'assoc_top1_pct':round(sum(x['top1'] for x in assoc),1),'assoc_top5_pct':round(sum(x['top5'] for x in assoc),1),'assoc_search_ms_avg':round(statistics.mean(x['ms'] for x in assoc),4),'word_info_ms':round(wi_ms,4),'llm_accuracy_pct':round(sum(x['correct'] for x in llm)*100/len(llm),1),'llm':llm,'word_info':wi,'exact':exact}
(BASE/'benchmark_ram_ultracompact_100k.json').write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in res.items() if k not in ('llm','word_info','exact')},ensure_ascii=False,indent=2),flush=True)
