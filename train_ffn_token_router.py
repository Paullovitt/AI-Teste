"""Treina um mapa dimensional por-token para prever energia dos blocos FFN."""
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from memory_transformer import ByteTransformer,TransformerConfig
BASE=Path(__file__).resolve().parent; DATA=BASE/'data'/'portuguese_memory_training'; CKPT=BASE/'checkpoints'/'portuguese_memory_transformer'/'original_final.pt'; OUT=BASE/'checkpoints'/'ffn_token_dimensional_router.pt'; RESULT=BASE/'results'/'ffn_token_dimensional_router_training.json'; BLOCK=64; POSITIONS=32

def seqs(split,n):
 a=np.load(DATA/f'{split}.npz');return torch.from_numpy(a['targets'][:n,:-1].astype('int64'))
def collect(model,cfg,seq,dev,batch=8):
 caps=[None]*cfg.n_layers;hs=[]
 for li,b in enumerate(model.blocks):
  hs.append(b.ffn_norm.register_forward_hook(lambda m,a,o,li=li:caps.__setitem__(li,o.detach())))
 xs=[[] for _ in range(cfg.n_layers)];ys=[[] for _ in range(cfg.n_layers)]; pos=torch.linspace(0,cfg.sequence_length-1,POSITIONS).long().to(dev);nb=cfg.d_ff//BLOCK
 for st in range(0,len(seq),batch):
  x=seq[st:st+batch].to(dev)
  with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):model(x)
  for li,b in enumerate(model.blocks):
   with torch.no_grad():
    h=caps[li].float(); sample=h.index_select(1,pos); gu=F.linear(sample,b.ffn.gate_up.weight.float());g,v=gu.chunk(2,-1);mid=F.silu(g)*v;energy=mid.view(sample.size(0),POSITIONS,nb,BLOCK).pow(2).mean(-1)
    xs[li].append(sample.abs().reshape(-1,cfg.d_model).cpu());ys[li].append(torch.log(energy+1e-8).reshape(-1,nb).cpu())
   del h,sample,gu,g,v,mid,energy
 for h in hs:h.remove()
 return [(torch.cat(xs[i]),torch.cat(ys[i])) for i in range(cfg.n_layers)]
def main():
 dev=torch.device('cuda');cp=torch.load(CKPT,map_location='cpu',weights_only=False);v=dict(cp['config']);v['memory_adapter_layers']=tuple(v['memory_adapter_layers']);cfg=TransformerConfig(**v);model=ByteTransformer(cfg,use_memory=False).eval().to(dev);model.load_state_dict(cp['model']);nb=cfg.d_ff//BLOCK
 tr=collect(model,cfg,seqs('train',320),dev);va=collect(model,cfg,seqs('validation',80),dev); mats=[];metrics=[]
 for li,((x,y),(xv,yv)) in enumerate(zip(tr,va)):
  lam=1e-3;w=torch.linalg.solve(x.T@x+lam*torch.eye(x.size(1)),x.T@y);pred=xv@w;m={'layer':li}
  for frac in (.5,.7,.8,.9,.95):
   k=max(1,round(nb*frac));truth=torch.topk(yv,k,dim=1).indices;guess=torch.topk(pred,k,dim=1).indices;eq=(truth[:,:,None]==guess[:,None,:]).any(-1).float().mean().item();m[f'top_{k}_recall_pct']=100*eq
  mats.append(w.T.contiguous());metrics.append(m);print(li,m,flush=True)
 torch.save({'block_size':BLOCK,'matrices':mats,'config':cfg.to_dict(),'metrics':metrics},OUT);RESULT.write_text(json.dumps({'train_token_samples_per_layer':len(tr[0][0]),'validation_token_samples_per_layer':len(va[0][0]),'metrics':metrics},indent=2),encoding='utf-8')
if __name__=='__main__':main()
