import json,time
from pathlib import Path
from dimensional_memory_indexed import IndexedDimensionalMemory
from benchmark_escala_memoria import make_record, clean_output
from benchmark_llm import run
BASE=Path(__file__).resolve().parent
N=100000
records=[make_record(i) for i in range(1,N+1)]
mem=IndexedDimensionalMemory().fit([{'id':r['id'],'text':r['text'],'recurrence':r['recurrence']} for r in records])
rows=[]
for i in [1,50000,100000]:
    e=records[i-1]
    q=f"Na máquina {e['name']}, informe exatamente o código de calibração, o intervalo de troca do filtro em horas e o fluido especificado."
    t0=time.perf_counter(); hits=mem.search(q,k=3); ms=(time.perf_counter()-t0)*1000
    ctx='\n'.join('- '+h['text'] for h in hits)
    p='/no_think Responda em português do Brasil em uma frase curta. Use somente a MEMÓRIA RECUPERADA e preserve exatamente código, horas e fluido.\n\nMEMÓRIA RECUPERADA:\n'+ctx+'\n\nPERGUNTA:\n'+q
    r=run(p,n_predict=80,ctx=4096,seed=2026+i); ans=clean_output(r.get('output',''))
    expected=[e['code'],e['hours'],e['fluid']]; ok=[x.casefold() in ans.casefold() for x in expected]
    row={'i':i,'retrieval_ms':round(ms,3),'all_correct':all(ok),'answer':ans,'expected':expected,'generation_tps':r.get('generation_tps'),'elapsed_s':r.get('elapsed_s'),'vram_peak_mb':r.get('vram_peak_mb')}; rows.append(row)
    print(json.dumps(row,ensure_ascii=False),flush=True)
(BASE/'teste_llm_indexado_100k.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
