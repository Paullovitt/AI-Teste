import json, random, re, statistics, time
from pathlib import Path
from benchmark_llm import run
from dimensional_memory import DimensionalMemory

BASE = Path(__file__).resolve().parent
OUT = BASE / 'benchmark_memoria_pesado.json'
REPORT = BASE / 'RELATORIO_MEMORIA_PESADO.txt'
random.seed(20260813)

# 250 memórias sintéticas privadas, cada uma com identificador e valores únicos.
records=[]
for i in range(1,251):
    name=f'NEBULA-{i:03d}'
    code=f'ZX-{(i*73+1901)%10000:04d}'
    hours=110 + ((i*37) % 690)
    fluid=f'FluxPro-{chr(65+(i%26))}{(i*11)%97:02d}'
    alarm=f'E{100+(i*17)%800}'
    pressure=18 + ((i*13)%47)
    text=(f'Na máquina {name}, o código de calibração é {code}; a troca do filtro deve ocorrer a cada {hours} horas; '
          f'o fluido especificado é {fluid}; o alarme {alarm} indica pressão abaixo de {pressure} bar no circuito auxiliar.')
    records.append({'id':f'R{i:03d}','text':text,'recurrence':1,
                    'name':name,'code':code,'hours':str(hours),'fluid':fluid,'alarm':alarm,'pressure':str(pressure)})

# Casos espalhados no começo/meio/fim do histórico.
target_indices=[3,57,121,188,247]
targets=[records[i-1] for i in target_indices]

history='\n'.join(f'- [{r["id"]}] {r["text"]}' for r in records)
mem=DimensionalMemory().fit(records)
mem.save(BASE/'memoria_pesada_250.json')


def clean(raw):
    s=(raw or '').replace('\r','')
    if '\n> ' in s:
        s=s.split('\n> ')[-1]
        if '\n' in s: s=s.split('\n',1)[1]
    s=re.sub(r'\n\[ Prompt:.*?\]\s*$', '', s, flags=re.S)
    if 'available commands:' in s and '> ' in s:
        s=s.split('> ',1)[-1]
        if '\n' in s: s=s.split('\n',1)[1]
    return s.strip()


def check(answer,t):
    low=answer.casefold()
    expected=[t['code'],t['hours'],t['fluid']]
    ok=[x.casefold() in low for x in expected]
    return {'correct_fields':sum(ok),'total_fields':3,'all_correct':all(ok),'expected':expected}

results=[]

# 1) MEMÓRIA PADRÃO: tudo no contexto do modelo.
for n,t in enumerate(targets,1):
    q=f'Na máquina {t["name"]}, informe exatamente: código de calibração, intervalo de troca do filtro em horas e fluido especificado.'
    prompt=("/no_think Responda em português do Brasil em uma única frase curta. Use somente o HISTÓRICO abaixo e preserve exatamente códigos, números e nomes.\n\n"
            "HISTÓRICO COMPLETO DA CONVERSA:\n"+history+"\n\nPERGUNTA:\n"+q)
    r=run(prompt,n_predict=80,ctx=8192,seed=2026+n)
    ans=clean(r['output'])
    results.append({'mode':'standard_full_context','case':n,'query':q,'answer':ans,'check':check(ans,t),
                    'prompt_chars':len(prompt),'retrieval_ms':0.0,
                    'elapsed_s':r['elapsed_s'],'generation_tps':r['generation_tps'],'prompt_tps':r['prompt_tps'],
                    'vram_peak_mb':r['vram_peak_mb'],'gpu_util_peak_pct':r['gpu_util_peak_pct'],
                    'power_peak_w':r['power_peak_w']})
    print(f'STD {n}/5 ok={results[-1]["check"]["all_correct"]} elapsed={r["elapsed_s"]}s vram={r["vram_peak_mb"]}MB', flush=True)

# 2) MEMÓRIA DIMENSIONAL: sem histórico bruto no contexto; só top-3 recuperados.
for n,t in enumerate(targets,1):
    q=f'Na máquina {t["name"]}, informe exatamente: código de calibração, intervalo de troca do filtro em horas e fluido especificado.'
    t0=time.perf_counter(); hits=mem.search(q,k=3); retrieval_ms=(time.perf_counter()-t0)*1000
    context='\n'.join(f'- [{h["id"]}] {h["text"]} (score={h["score"]})' for h in hits)
    prompt=("/no_think Responda em português do Brasil em uma única frase curta. Sua única memória é MEMÓRIA RECUPERADA. "
            "Use somente ela e preserve exatamente códigos, números e nomes.\n\nMEMÓRIA RECUPERADA:\n"+context+"\n\nPERGUNTA:\n"+q)
    r=run(prompt,n_predict=80,ctx=4096,seed=2026+n)
    ans=clean(r['output'])
    results.append({'mode':'dimensional_retrieval','case':n,'query':q,'answer':ans,'check':check(ans,t),
                    'hits':[{'id':h['id'],'score':h['score']} for h in hits],
                    'prompt_chars':len(prompt),'retrieval_ms':round(retrieval_ms,4),
                    'elapsed_s':r['elapsed_s'],'generation_tps':r['generation_tps'],'prompt_tps':r['prompt_tps'],
                    'vram_peak_mb':r['vram_peak_mb'],'gpu_util_peak_pct':r['gpu_util_peak_pct'],
                    'power_peak_w':r['power_peak_w']})
    print(f'DIM {n}/5 ok={results[-1]["check"]["all_correct"]} retrieval={retrieval_ms:.3f}ms elapsed={r["elapsed_s"]}s vram={r["vram_peak_mb"]}MB', flush=True)


def summary(mode):
    xs=[x for x in results if x['mode']==mode]
    nums=lambda key:[x[key] for x in xs if isinstance(x.get(key),(int,float)) and x.get(key) is not None]
    return {
      'cases':len(xs),
      'all_correct_cases':sum(x['check']['all_correct'] for x in xs),
      'field_accuracy_pct':round(100*sum(x['check']['correct_fields'] for x in xs)/(len(xs)*3),1),
      'avg_prompt_chars':round(statistics.mean(nums('prompt_chars')),1),
      'avg_retrieval_ms':round(statistics.mean(nums('retrieval_ms')),4),
      'avg_elapsed_s':round(statistics.mean(nums('elapsed_s')),3),
      'avg_generation_tps':round(statistics.mean(nums('generation_tps')),2),
      'avg_prompt_tps':round(statistics.mean(nums('prompt_tps')),2),
      'avg_vram_peak_mb':round(statistics.mean(nums('vram_peak_mb')),1),
      'max_vram_peak_mb':max(nums('vram_peak_mb')),
      'avg_gpu_peak_pct':round(statistics.mean(nums('gpu_util_peak_pct')),1),
      'avg_power_peak_w':round(statistics.mean(nums('power_peak_w')),1),
    }

report={
 'dataset':{'memory_records':len(records),'dimensions':len(mem.vocab),'directed_edges':len(mem.edges),'full_history_chars':len(history),
            'memory_file_bytes':(BASE/'memoria_pesada_250.json').stat().st_size},
 'summary':{'standard_full_context':summary('standard_full_context'),'dimensional_retrieval':summary('dimensional_retrieval')},
 'results':results
}
OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')

s=report['summary']; a=s['standard_full_context']; b=s['dimensional_retrieval']
lines=[
 'BENCHMARK PESADO: MEMÓRIA PADRÃO vs MEMÓRIA DIMENSIONAL',
 '======================================================',
 f"Memórias: {len(records)} | dimensões esparsas: {len(mem.vocab)} | arestas direcionadas: {len(mem.edges)}",
 f"Histórico completo: {len(history):,} caracteres | arquivo dimensional: {report['dataset']['memory_file_bytes']:,} bytes",
 '',
 'MEMÓRIA PADRÃO (histórico completo no contexto):', json.dumps(a,ensure_ascii=False,indent=2), '',
 'MEMÓRIA DIMENSIONAL (top-3 recuperados):', json.dumps(b,ensure_ascii=False,indent=2), '',
 f"Redução média de caracteres de prompt: {100*(1-b['avg_prompt_chars']/a['avg_prompt_chars']):.1f}%",
 f"Redução média de tempo total: {100*(1-b['avg_elapsed_s']/a['avg_elapsed_s']):.1f}%",
 f"Diferença média de VRAM pico: {b['avg_vram_peak_mb']-a['avg_vram_peak_mb']:+.1f} MB",
]
REPORT.write_text('\n'.join(lines),encoding='utf-8')
print('\n=== RESUMO ===')
print(json.dumps(report['summary'],ensure_ascii=False,indent=2))
