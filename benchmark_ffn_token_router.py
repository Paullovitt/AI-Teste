import json,math,statistics,time
from pathlib import Path
import torch
import torch.nn.functional as F
from benchmark_dimensional_architecture import load_inputs,load_config_and_state,collect_dense_reference,build_model,valid_token_count
from dimensional_routing_transformer import RoutingConfig
BASE=Path(__file__).resolve().parent;ROUTER=BASE/'checkpoints'/'ffn_token_dimensional_router.pt';OUT=BASE/'results'/'benchmark_ffn_token_router_latest.json'
def main():
 dev=torch.device('cuda');x,y=load_inputs(96);cfg,state=load_config_and_state();refs,dense=collect_dense_reference(cfg,state,x,y,4,dev);mats=torch.load(ROUTER,map_location='cpu',weights_only=False)['matrices'];rows=[]
 for frac in (.5,.7,.8,.9,.95):
  rc=RoutingConfig(ffn_mode='predicted_mask',ffn_block_size=64,ffn_active_fraction=frac,moe_experts=5,moe_active_experts=5);model=build_model(cfg,state,rc,dev)
  for li,m in enumerate(mats):model.blocks[li].ffn.block_importance.copy_(m.to(dev,dtype=model.blocks[li].ffn.block_importance.dtype))
  losses=[];agree=[];total=0
  for bi,st in enumerate(range(0,len(x),4)):
   xi=x[st:st+4].to(dev);yi=y[st:st+4].to(dev);ref=refs[bi].to(dev,dtype=torch.bfloat16)
   with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):logits=model(xi);loss=F.cross_entropy(logits.transpose(1,2),yi,ignore_index=-100,reduction='sum')
   valid=yi.ne(-100);losses.append(float(loss));total+=valid_token_count(yi);agree.append(float((logits.argmax(-1)[valid]==ref.argmax(-1)[valid]).float().mean()))
  loss=sum(losses)/total;r={'active_fraction':frac,'ppl':math.exp(loss),'ppl_change_pct':100*(math.exp(loss)/dense['ppl']-1),'top1_agreement_pct':100*statistics.mean(agree)};rows.append(r);print(r,flush=True)
 OUT.write_text(json.dumps({'dense':dense,'results':rows,'note':'predicted_mask computes dense gate/up to evaluate router fidelity only'},indent=2),encoding='utf-8')
if __name__=='__main__':main()
