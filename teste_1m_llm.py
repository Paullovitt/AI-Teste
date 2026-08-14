import json, time
from pathlib import Path
from benchmark_escala_memoria import make_record, clean_output
from benchmark_llm import run
from dimensional_memory_final import DimensionalMemoryFinal

BASE=Path(__file__).resolve().parent
N=1_000_000

def records():
    for i in range(1,N+1):
        r=make_record(i)
        yield {"id":r["id"],"text":r["text"],"recurrence":r["recurrence"]}

t0=time.perf_counter()
mem=DimensionalMemoryFinal(BASE/'ultra_v3fast_docstore_1m_llm.bin').fit(records())
fit_s=time.perf_counter()-t0

i=N
exp=make_record(i)
q=f"Na máquina {exp['name']}, informe exatamente o código de calibração, o intervalo de troca do filtro em horas e o fluido especificado."
t0=time.perf_counter(); hits=mem.search(q,k=3); retrieval_ms=(time.perf_counter()-t0)*1000
context='\n'.join(f"- {h['text']}" for h in hits)
prompt=("/no_think Responda em português do Brasil em uma frase curta. Use somente a MEMÓRIA RECUPERADA. "
        "Copie exatamente código, horas e fluido, sem inventar.\n\nMEMÓRIA RECUPERADA:\n"+context+"\n\nPERGUNTA:\n"+q)
rr=run(prompt,n_predict=80,ctx=4096,seed=2026+i)
ans=clean_output(rr.get('output',''))
fields=[exp['code'],exp['hours'],exp['fluid']]
result={
    'records':N,'fit_s':round(fit_s,3),'retrieval_ms':round(retrieval_ms,4),
    'top1_id':hits[0]['id'] if hits else None,'expected_id':exp['id'],
    'expected_fields':fields,'answer':ans,
    'all_correct':all(x.casefold() in ans.casefold() for x in fields),
    'generation_tps':rr.get('generation_tps'),'prompt_tps':rr.get('prompt_tps'),
    'elapsed_s':rr.get('elapsed_s'),'vram_peak_mb':rr.get('vram_peak_mb')
}
(BASE/'results'/'teste_1m_llm_latest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False,indent=2))
