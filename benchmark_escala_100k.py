import json, statistics, time
from pathlib import Path
from benchmark_escala_memoria import make_record, rss_mb, clean_output
from dimensional_memory import DimensionalMemory
from benchmark_llm import run

BASE=Path(__file__).resolve().parent
N=100000
print('=== DATASET 100,000 ===', flush=True)
mem0=rss_mb(); t0=time.perf_counter()
records=[make_record(i) for i in range(1,N+1)]
gen_s=time.perf_counter()-t0; mem_records=rss_mb()
fit_records=[{'id':r['id'],'text':r['text'],'recurrence':r['recurrence']} for r in records]
t0=time.perf_counter(); mem=DimensionalMemory().fit(fit_records); fit_s=time.perf_counter()-t0; mem_fit=rss_mb()
indices=[1,N//2,N]
searches=[]
for j,i in enumerate(indices,1):
    exp=records[i-1]
    q=f"Na máquina {exp['name']}, qual é o código de calibração, o intervalo de troca do filtro e o fluido especificado?"
    t0=time.perf_counter(); hits=mem.search(q,k=3); ms=(time.perf_counter()-t0)*1000
    ok=bool(hits and hits[0]['id']==exp['id'])
    searches.append({'i':i,'ms':round(ms,3),'top1_ok':ok,'top_ids':[h['id'] for h in hits]})
    print(f'SEARCH {j}/3 i={i} {ms:.1f}ms top1={ok}', flush=True)
llm=[]
for i in [1,N]:
    exp=records[i-1]
    q=f"Na máquina {exp['name']}, informe exatamente o código de calibração, o intervalo de troca do filtro em horas e o fluido especificado."
    t0=time.perf_counter(); hits=mem.search(q,k=3); retrieval_ms=(time.perf_counter()-t0)*1000
    context='\n'.join(f"- {h['text']}" for h in hits)
    prompt=("/no_think Responda em português do Brasil em uma frase curta. Use somente a MEMÓRIA RECUPERADA. Copie exatamente código, horas e fluido, sem inventar.\n\nMEMÓRIA RECUPERADA:\n"+context+"\n\nPERGUNTA:\n"+q)
    rr=run(prompt,n_predict=80,ctx=4096,seed=2026+i)
    ans=clean_output(rr.get('output',''))
    fields=[exp['code'],exp['hours'],exp['fluid']]; oks=[x.casefold() in ans.casefold() for x in fields]
    llm.append({'i':i,'retrieval_ms':round(retrieval_ms,3),'answer':ans,'expected':fields,'field_ok':oks,'all_correct':all(oks),'elapsed_s':rr.get('elapsed_s'),'generation_tps':rr.get('generation_tps'),'vram_peak_mb':rr.get('vram_peak_mb')})
    print(f"LLM i={i} correct={all(oks)} t={rr.get('elapsed_s')}s vram={rr.get('vram_peak_mb')}MB", flush=True)
history_chars=sum(len(r['text'])+3 for r in records)
facts_path=BASE/'memoria_fatos_100000.jsonl'; t0=time.perf_counter()
with facts_path.open('w',encoding='utf-8') as f:
    for r in records:
        f.write(json.dumps({'id':r['id'],'text':r['text'],'recurrence':r['recurrence']},ensure_ascii=False,separators=(',',':'))+'\n')
save_s=time.perf_counter()-t0
res={'n':N,'dimensions':len(mem.vocab),'directed_edges':len(mem.edges),'history_chars':history_chars,'approx_tokens_range':[round(history_chars/4),round(history_chars/3)],'generation_records_s':round(gen_s,3),'fit_s':round(fit_s,3),'save_facts_s':round(save_s,3),'facts_disk_mb':round(facts_path.stat().st_size/1024/1024,3),'rss_before_mb':round(mem0,1),'rss_records_mb':round(mem_records,1),'rss_after_fit_mb':round(mem_fit,1),'rss_delta_fit_mb':round(mem_fit-mem0,1),'search_top1_accuracy_pct':round(sum(x['top1_ok'] for x in searches)*100/len(searches),1),'search_ms_avg':round(statistics.mean(x['ms'] for x in searches),3),'search_ms_max':round(max(x['ms'] for x in searches),3),'searches':searches,'llm_tests':llm,'llm_accuracy_pct':round(sum(x['all_correct'] for x in llm)*100/len(llm),1)}
(BASE/'benchmark_escala_100000.json').write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8')
print('RESULT',json.dumps({k:v for k,v in res.items() if k not in ('searches','llm_tests')},ensure_ascii=False),flush=True)
