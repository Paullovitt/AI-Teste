import json, time, re
from pathlib import Path
from benchmark_llm import run
from dimensional_memory import DimensionalMemory

BASE=Path(__file__).resolve().parent
records=[
 {"id":"A1","recurrence":8,"text":"No Projeto Atlas, a manutenção preventiva principal deve ser realizada a cada 180 horas de operação."},
 {"id":"A2","recurrence":7,"text":"O Projeto Atlas utiliza exclusivamente o fluido de corte LubroMax V7 no circuito principal."},
 {"id":"A3","recurrence":6,"text":"Após trocar a correia do eixo X do Projeto Atlas, medir a tensão entre 85 e 95 Hz e depois executar o homing dos eixos."},
 {"id":"A4","recurrence":9,"text":"No Projeto Atlas, o alarme E47 indica pressão baixa no circuito de lubrificação."},
 {"id":"A5","recurrence":7,"text":"Quando ocorrer o alarme E47 no Projeto Atlas, verificar primeiro o nível do reservatório de óleo e depois o sensor de pressão P3."},
 {"id":"A6","recurrence":5,"text":"A temperatura normal do spindle do Projeto Atlas fica entre 38 e 52 graus Celsius em regime contínuo."},
 {"id":"O1","recurrence":6,"text":"A máquina Orion recebe manutenção preventiva a cada 120 horas de operação."},
 {"id":"O2","recurrence":6,"text":"A máquina Orion utiliza fluido de corte CutPro A2."},
 {"id":"N1","recurrence":3,"text":"Na máquina Nexus, o alarme E47 está associado ao sensor da porta de segurança e não ao sistema de lubrificação."},
 {"id":"G1","recurrence":4,"text":"Antes de qualquer manutenção mecânica, desligar a máquina e seguir o procedimento de bloqueio de energia aplicável."}
]
mem=DimensionalMemory().fit(records)
mem.save(BASE/'memoria_dimensional.json')

queries=[
 ("Q1","No Projeto Atlas, qual é o intervalo da manutenção preventiva e qual fluido de corte devo usar?"),
 ("Q2","No Projeto Atlas, depois de trocar a correia do eixo X, qual ajuste e procedimento devo fazer?"),
 ("Q3","O Projeto Atlas mostrou alarme E47. O que ele significa e o que devo verificar primeiro?"),
]

def clean(raw):
    s=raw.replace('\r','')
    # pega conteúdo depois do último prompt de conversa
    if '\n> ' in s:
        s=s.split('\n> ')[-1]
        if '\n' in s: s=s.split('\n',1)[1]
    s=re.sub(r'\n\[ Prompt:.*?\]\s*$', '', s, flags=re.S)
    # remove banner caso permaneça
    if 'available commands:' in s and '> ' in s:
        s=s.split('> ',1)[-1]
        if '\n' in s:s=s.split('\n',1)[1]
    return s.strip()

results=[]
for qid,q in queries:
    p0=("/no_think Responda em português do Brasil, de forma objetiva. "
        "Não invente especificações privadas de máquinas. Se a informação não estiver disponível no seu conhecimento, diga que não há dados suficientes. Pergunta: "+q)
    b=run(p0,n_predict=120,ctx=4096,seed=2026)
    b['answer']=clean(b['output']); b.pop('output',None); b.pop('stderr_tail',None)

    t0=time.perf_counter(); hits=mem.search(q,k=2); retrieval_ms=(time.perf_counter()-t0)*1000
    context='\n'.join(f"- [{h['id']}] {h['text']} (recorrência registrada: {h['recurrence']})" for h in hits)
    p1=("/no_think Você recebeu uma memória externa matemática recuperada por similaridade vetorial esparsa e relações de recorrência. "
        "Responda em português do Brasil em no máximo 3 frases usando somente os fatos presentes nessa memória. Preserve exatamente números, unidades, nomes e códigos. Não acrescente fatos de outras máquinas.\n\n"
        "MEMÓRIA RECUPERADA:\n"+context+"\n\nPERGUNTA: "+q)
    m=run(p1,n_predict=120,ctx=4096,seed=2026)
    m['answer']=clean(m['output']); m.pop('output',None); m.pop('stderr_tail',None)
    results.append({"id":qid,"query":q,"retrieval_ms":round(retrieval_ms,4),"retrieved":hits,"baseline":b,"with_memory":m})

report={
 "memory":{"dimensions":len(mem.vocab),"records":len(records),"directed_edges":len(mem.edges),"atlas":mem.word_info('atlas',10)},
 "tests":results
}
(BASE/'comparativo_memoria.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({"memory":report['memory'],"tests":[{"id":x['id'],"retrieval_ms":x['retrieval_ms'],"baseline_answer":x['baseline']['answer'],"memory_answer":x['with_memory']['answer'],"baseline_tps":x['baseline']['generation_tps'],"memory_tps":x['with_memory']['generation_tps'],"baseline_vram":x['baseline']['vram_peak_mb'],"memory_vram":x['with_memory']['vram_peak_mb'],"hits":[(h['id'],h['score']) for h in x['retrieved']]} for x in results]},ensure_ascii=False,indent=2))
