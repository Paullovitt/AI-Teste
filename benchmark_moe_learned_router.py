"""Avalia pseudo-MoE FFN com mapa dimensional aprendido."""
import json,math,statistics,time
from pathlib import Path
import torch
import torch.nn.functional as F
from benchmark_dimensional_architecture import load_inputs,load_config_and_state,collect_dense_reference,build_model,valid_token_count
from dimensional_routing_transformer import RoutingConfig
BASE=Path(__file__).resolve().parent; ROUTER=BASE/'checkpoints'/'ffn_dimensional_router.pt'; OUT=BASE/'results'/'benchmark_moe_learned_router_latest.json'
def run_one(active,cfg,state,x,y,refs,mats):
 dev=torch.device('cuda'); rc=RoutingConfig(ffn_mode='moe',ffn_block_size=64,moe_experts=5,moe_active_experts=active); model=build_model(cfg,state,rc,dev)
 for li,m in enumerate(mats): model.blocks[li].ffn.block_importance.copy_(m.to(dev,dtype=model.blocks[li].ffn.block_importance.dtype))
 losses=[];times=[];agree=[];total=0; ac=torch.autocast('cuda',dtype=torch.bfloat16)
 for i in range(len(x)):
  xi=x[i:i+1].to(dev); yi=y[i:i+1].to(dev); ref=refs[i].to(dev,dtype=torch.bfloat16)
  with torch.inference_mode(),ac:
   torch.cuda.synchronize();t=time.perf_counter();logits=model(xi);torch.cuda.synchronize();times.append(time.perf_counter()-t);loss=F.cross_entropy(logits.transpose(1,2),yi,ignore_index=-100,reduction='sum')
  valid=yi.ne(-100);losses.append(float(loss));total+=valid_token_count(yi);agree.append(float((logits.argmax(-1)[valid]==ref.argmax(-1)[valid]).float().mean()))
 loss=sum(losses)/total;return {'active_experts':active,'active_fraction':active/5,'ppl':math.exp(loss),'top1_agreement_pct':100*statistics.mean(agree),'target_tokens_s':total/sum(times)}
def main():
 dev=torch.device('cuda');x,y=load_inputs(96);cfg,state=load_config_and_state();refs,dense=collect_dense_reference(cfg,state,x,y,1,dev);mats=torch.load(ROUTER,map_location='cpu',weights_only=False)['matrices'];rows=[]
 for active in (4,3,2,1):
  r=run_one(active,cfg,state,x,y,refs,mats);r['ppl_change_pct']=100*(r['ppl']/dense['ppl']-1);r['throughput_change_pct']=100*(r['target_tokens_s']/dense['target_tokens_s']-1);rows.append(r);print(r,flush=True)
 OUT.write_text(json.dumps({'dense':dense,'results':rows},indent=2),encoding='utf-8')
if __name__=='__main__':main()
