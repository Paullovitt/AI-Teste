import json, math, os, random, statistics, sys, time
from pathlib import Path

try:
    import psutil
except Exception:
    psutil = None

from dimensional_memory import DimensionalMemory
from benchmark_llm import run

BASE = Path(__file__).resolve().parent


def make_record(i):
    # Dados determinísticos e exclusivos para validar recuperação exata.
    name = f"NEBULA-{i:06d}"
    code = f"ZX-{(i * 7919 + 104729) % 900000 + 100000:06d}"
    hours = 80 + ((i * 37) % 421)
    fluid = f"FluxPro-{chr(65 + (i % 26))}{(i * 13) % 97:02d}"
    alarm = f"E{100 + (i % 800):03d}"
    pressure = 20 + ((i * 17) % 51)
    text = (
        f"Na máquina {name}, o código de calibração é {code}; "
        f"a troca do filtro ocorre a cada {hours} horas; "
        f"o fluido especificado é {fluid}; "
        f"o alarme {alarm} indica pressão abaixo de {pressure} bar no circuito auxiliar."
    )
    return {
        "id": f"R{i:06d}",
        "text": text,
        "recurrence": 1 + (i % 9),
        "name": name,
        "code": code,
        "hours": str(hours),
        "fluid": fluid,
        "alarm": alarm,
        "pressure": str(pressure),
    }


def rss_mb():
    if not psutil:
        return None
    return psutil.Process(os.getpid()).memory_info().rss / (1024*1024)


def check_hit(hit, expected):
    if not hit:
        return False
    return hit.get("id") == expected["id"]


def clean_output(raw):
    import re
    s=(raw or "").replace("\r","")
    if "\n> " in s:
        s=s.split("\n> ")[-1]
        if "\n" in s: s=s.split("\n",1)[1]
    s=re.sub(r"\n\[ Prompt:.*?\]\s*$", "", s, flags=re.S)
    if "available commands:" in s and "> " in s:
        s=s.split("> ",1)[-1]
        if "\n" in s:s=s.split("\n",1)[1]
    return s.strip()


def benchmark(n, run_llm=True):
    print(f"\n=== DATASET {n:,} ===", flush=True)
    mem0 = rss_mb()
    t0=time.perf_counter()
    records=[make_record(i) for i in range(1,n+1)]
    gen_s=time.perf_counter()-t0
    mem_records=rss_mb()

    fit_records=[{"id":r["id"],"text":r["text"],"recurrence":r["recurrence"]} for r in records]
    t0=time.perf_counter()
    mem=DimensionalMemory().fit(fit_records)
    fit_s=time.perf_counter()-t0
    mem_fit=rss_mb()

    history_chars=sum(len(r["text"])+3 for r in records)
    # estimativa conservadora; português neste tipo de texto costuma ficar ~3-4 chars/token.
    approx_tokens_4=math.ceil(history_chars/4)
    approx_tokens_3=math.ceil(history_chars/3)

    # Pontos distribuídos por todo o conjunto + amostra pseudoaleatória determinística.
    indices=sorted(set([1, max(1,n//10), max(1,n//4), max(1,n//2), max(1,3*n//4), max(1,9*n//10), n]))
    rng=random.Random(20260813+n)
    while len(indices)<10:
        indices.append(rng.randint(1,n))
        indices=sorted(set(indices))

    searches=[]
    for j,i in enumerate(indices[:10],1):
        exp=records[i-1]
        q=f"Na máquina {exp['name']}, qual é o código de calibração, o intervalo de troca do filtro e o fluido especificado?"
        t0=time.perf_counter(); hits=mem.search(q,k=3); dt=(time.perf_counter()-t0)*1000
        ok=check_hit(hits[0] if hits else None, exp)
        searches.append({"i":i,"query":q,"ms":round(dt,3),"top1_ok":ok,"top_ids":[h['id'] for h in hits],"top_scores":[h['score'] for h in hits]})
        print(f"SEARCH {j}/10 i={i} {dt:.1f}ms top1={ok}", flush=True)

    # Faça 3 gerações reais usando apenas as memórias recuperadas, em posições distantes.
    llm_tests=[]
    if run_llm:
        for i in [1, max(1,n//2), n]:
            exp=records[i-1]
            q=f"Na máquina {exp['name']}, informe exatamente o código de calibração, o intervalo de troca do filtro em horas e o fluido especificado."
            t0=time.perf_counter(); hits=mem.search(q,k=3); retrieval_ms=(time.perf_counter()-t0)*1000
            context='\n'.join(f"- {h['text']}" for h in hits)
            prompt=("/no_think Responda em português do Brasil em uma frase curta. Use somente a MEMÓRIA RECUPERADA. "
                    "Copie exatamente código, horas e fluido, sem inventar.\n\nMEMÓRIA RECUPERADA:\n"+context+"\n\nPERGUNTA:\n"+q)
            rr=run(prompt,n_predict=80,ctx=4096,seed=2026+i)
            ans=clean_output(rr.get('output',''))
            fields=[exp['code'],exp['hours'],exp['fluid']]
            ok_fields=[x.casefold() in ans.casefold() for x in fields]
            llm_tests.append({"i":i,"retrieval_ms":round(retrieval_ms,3),"answer":ans,"expected":fields,"field_ok":ok_fields,"all_correct":all(ok_fields),
                              "elapsed_s":rr.get('elapsed_s'),"generation_tps":rr.get('generation_tps'),"prompt_tps":rr.get('prompt_tps'),"vram_peak_mb":rr.get('vram_peak_mb')})
            print(f"LLM i={i} correct={all(ok_fields)} t={rr.get('elapsed_s')}s vram={rr.get('vram_peak_mb')}MB", flush=True)

    # Salva uma representação compacta dos fatos, não o JSON vetorial gigante.
    facts_path=BASE/f"memoria_fatos_{n}.jsonl"
    t0=time.perf_counter()
    with facts_path.open('w',encoding='utf-8') as f:
        for r in records:
            f.write(json.dumps({"id":r['id'],"text":r['text'],"recurrence":r['recurrence']},ensure_ascii=False,separators=(',',':'))+'\n')
    save_s=time.perf_counter()-t0
    disk_bytes=facts_path.stat().st_size

    result={
        "n":n,
        "dimensions":len(mem.vocab),
        "directed_edges":len(mem.edges),
        "history_chars":history_chars,
        "approx_tokens_range":[approx_tokens_4,approx_tokens_3],
        "generation_records_s":round(gen_s,3),
        "fit_s":round(fit_s,3),
        "save_facts_s":round(save_s,3),
        "facts_disk_bytes":disk_bytes,
        "facts_disk_mb":round(disk_bytes/1024/1024,3),
        "rss_before_mb":round(mem0,1) if mem0 else None,
        "rss_records_mb":round(mem_records,1) if mem_records else None,
        "rss_after_fit_mb":round(mem_fit,1) if mem_fit else None,
        "rss_delta_fit_mb":round(mem_fit-mem0,1) if mem_fit and mem0 else None,
        "search_top1_accuracy_pct":round(sum(x['top1_ok'] for x in searches)*100/len(searches),1),
        "search_ms_avg":round(statistics.mean(x['ms'] for x in searches),3),
        "search_ms_p50":round(statistics.median(x['ms'] for x in searches),3),
        "search_ms_max":round(max(x['ms'] for x in searches),3),
        "searches":searches,
        "llm_tests":llm_tests,
        "llm_accuracy_pct":round(sum(x['all_correct'] for x in llm_tests)*100/max(1,len(llm_tests)),1) if llm_tests else None,
    }
    out=BASE/f"benchmark_escala_{n}.json"
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print("RESULT",json.dumps({k:v for k,v in result.items() if k not in ('searches','llm_tests')},ensure_ascii=False), flush=True)
    return result


if __name__=='__main__':
    n=int(sys.argv[1]) if len(sys.argv)>1 else 10000
    run_llm=not (len(sys.argv)>2 and sys.argv[2]=='--no-llm')
    benchmark(n,run_llm)
