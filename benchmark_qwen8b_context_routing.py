"""Proxy no Qwen3 8B para roteamento de contexto/KV.

Nao altera o kernel interno do GGUF. Compara as fontes de contexto que um KV
seletivo manteria: historico completo, somente janela local, dimensional e
hibrido (local + dimensional). O objetivo e validar no modelo grande que a
selecao preserva fatos antes do porte para o kernel do llama.cpp.
"""
import json,time
from pathlib import Path
from benchmark_escala_memoria import make_record
from benchmark_llm import run,extract_generated_answer
from benchmark_original_vs_v3fast_qwen3_8b import RESPONSE_MARKER,count_tokens,evaluate_answer,question_for
from dimensional_memory_final import DimensionalMemoryFinal
BASE=Path(__file__).resolve().parent; OUT=BASE/'results'/'benchmark_qwen8b_context_routing_latest.json'

def prompt(label,text,q):
 return f"/no_think Use exclusivamente {label}. Responda em uma linha no formato CODIGO | HORAS | FLUIDO | ALARME | PRESSAO. Nao invente.\n\n{label}:\n{text}\n\nPERGUNTA:\n{q}\n\n{RESPONSE_MARKER}"

def execute(mode,p,target,ctx,retrieval_ms=0.0,ids=None):
 rr=run(p,n_predict=64,ctx=ctx,seed=4200+target['id'].__hash__()%1000,temperature=0.0); ans=extract_generated_answer(rr.get('output',''),RESPONSE_MARKER); ev=evaluate_answer(ans,target)
 return {'mode':mode,'prompt_tokens':count_tokens(p),'prompt_chars':len(p),'retrieval_ms':retrieval_ms,'retrieved_ids':ids or [],'elapsed_s':rr['elapsed_s'],'generation_tps':rr['generation_tps'],'prompt_tps':rr['prompt_tps'],'vram_peak_mb':rr['vram_peak_mb'],'answer':ans,'evaluation':ev}

def main():
 rows=[make_record(i) for i in range(1,181)]; memory=DimensionalMemoryFinal(BASE/'qwen8b_routing_proxy.bin').fit(rows); local=rows[-8:]; local_ids={r['id'] for r in local}; results=[]
 for target_i in (37,109):
  target=rows[target_i-1]; q=question_for(target); history='\n'.join('- '+r['text'] for r in rows); local_text='\n'.join('- '+r['text'] for r in local)
  t=time.perf_counter(); hits=memory.search(q,k=3); ms=(time.perf_counter()-t)*1000
  dim_text='\n'.join('- '+h['text'] for h in hits)
  hybrid_records=[h['text'] for h in hits]+[r['text'] for r in local if r['id'] not in {h['id'] for h in hits}]
  hybrid_text='\n'.join('- '+x for x in hybrid_records)
  case={'target':target['id'],'name':target['name'],'modes':[]}
  for mode,p,ctx,rms,ids in [
   ('full',prompt('HISTORICO COMPLETO',history,q),16384,0.0,[]),
   ('local8',prompt('JANELA LOCAL',local_text,q),4096,0.0,list(local_ids)),
   ('dimensional_top3',prompt('MEMORIA DIMENSIONAL',dim_text,q),4096,ms,[h['id'] for h in hits]),
   ('hybrid_local8_top3',prompt('CONTEXTO HIBRIDO',hybrid_text,q),4096,ms,[h['id'] for h in hits]+list(local_ids)),
  ]:
   r=execute(mode,p,target,ctx,rms,ids); case['modes'].append(r); print(target_i,mode,r['evaluation']['correct_fields'],r['prompt_tokens'],r['elapsed_s'],r['vram_peak_mb'],flush=True)
  results.append(case)
 memory.close(); OUT.write_text(json.dumps({'model':'Qwen3-8B-Q4_K_M.gguf','record_count':180,'local_records':8,'results':results,'note':'Proxy de selecao de contexto; nao modifica o KV interno do llama.cpp.'},ensure_ascii=False,indent=2),encoding='utf-8')
 print('OUT='+str(OUT))
if __name__=='__main__':main()
