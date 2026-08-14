"""Compara roteador FFN por pesos vs mapa dimensional aprendido."""
import json, math, statistics, time
from pathlib import Path
import torch
import torch.nn.functional as F
from benchmark_dimensional_architecture import load_inputs, load_config_and_state, collect_dense_reference, build_model, valid_token_count
from dimensional_routing_transformer import RoutingConfig
BASE=Path(__file__).resolve().parent; ROUTER=BASE/'checkpoints'/'ffn_dimensional_router.pt'; OUT=BASE/'results'/'benchmark_ffn_learned_router_latest.json'

def eval_mode(name,cfg,state,tokens,labels,refs,matrices=None):
    dev=torch.device('cuda'); model=build_model(cfg,state,RoutingConfig(ffn_mode='block_sparse',ffn_block_size=64,ffn_active_fraction=name[1],moe_experts=5,moe_active_experts=5),dev)
    if matrices is not None:
        for li,m in enumerate(matrices): model.blocks[li].ffn.block_importance.copy_(m.to(dev,dtype=model.blocks[li].ffn.block_importance.dtype))
    losses=[]; times=[]; agrees=[]; deltas=[]; total=0
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); ac=torch.autocast('cuda',dtype=torch.bfloat16)
    for i in range(len(tokens)):
        x=tokens[i:i+1].to(dev); y=labels[i:i+1].to(dev); ref=refs[i].to(dev,dtype=torch.bfloat16)
        with torch.inference_mode(),ac:
            torch.cuda.synchronize(); t=time.perf_counter(); logits=model(x); torch.cuda.synchronize(); times.append(time.perf_counter()-t)
            loss=F.cross_entropy(logits.transpose(1,2),y,ignore_index=-100,reduction='sum')
        valid=y.ne(-100); losses.append(float(loss)); total+=valid_token_count(y); agrees.append(float((logits.argmax(-1)[valid]==ref.argmax(-1)[valid]).float().mean())); deltas.append(float((logits[valid]-ref[valid]).abs().mean()))
    loss=sum(losses)/total
    return {'router':name[0],'active_fraction_requested':name[1],'active_fraction_actual':model.last_routing_stats['ffn_active_fraction_mean'],'loss':loss,'ppl':math.exp(loss),'top1_agreement_pct':100*statistics.mean(agrees),'mean_abs_logit_delta':statistics.mean(deltas),'target_tokens_s':total/sum(times),'torch_peak_mb':torch.cuda.max_memory_allocated()/1024**2}

def main():
    dev=torch.device('cuda'); examples=96; x,y=load_inputs(examples); cfg,state=load_config_and_state(); refs,dense=collect_dense_reference(cfg,state,x,y,1,dev); learned=torch.load(ROUTER,map_location='cpu',weights_only=False)['matrices']
    rows=[]
    for frac in (.5,.7,.8,.9,.95):
        for kind,mats in [('heuristic',None),('learned',learned)]:
            r=eval_mode((kind,frac),cfg,state,x,y,refs,mats); r['ppl_change_pct']=100*(r['ppl']/dense['ppl']-1); r['throughput_change_pct']=100*(r['target_tokens_s']/dense['target_tokens_s']-1); rows.append(r)
            print(f"{kind} {frac:.0%}: ppl={r['ppl']:.4f} {r['ppl_change_pct']:+.2f}% agree={r['top1_agreement_pct']:.2f}% tok/s={r['target_tokens_s']:.0f} ({r['throughput_change_pct']:+.1f}%)",flush=True)
    OUT.write_text(json.dumps({'dense':dense,'results':rows,'router_training':str(ROUTER.relative_to(BASE))},ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
