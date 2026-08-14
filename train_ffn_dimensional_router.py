"""Aprende um mapa dimensional hidden->blocos FFN mantendo o Transformer congelado."""
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from memory_transformer import ByteTransformer, TransformerConfig

BASE=Path(__file__).resolve().parent
DATA=BASE/'data'/'portuguese_memory_training'
CKPT=BASE/'checkpoints'/'portuguese_memory_transformer'/'original_final.pt'
OUT=BASE/'checkpoints'/'ffn_dimensional_router.pt'
RESULT=BASE/'results'/'ffn_dimensional_router_training.json'
BLOCK=64

def load_sequences(split,limit):
    a=np.load(DATA/f'{split}.npz'); return torch.from_numpy(a['targets'][:limit,:-1].astype('int64'))

def main():
    dev=torch.device('cuda'); cp=torch.load(CKPT,map_location='cpu',weights_only=False); vals=dict(cp['config']); vals['memory_adapter_layers']=tuple(vals['memory_adapter_layers']); cfg=TransformerConfig(**vals)
    model=ByteTransformer(cfg,use_memory=False).eval().to(dev); model.load_state_dict(cp['model'])
    if cfg.d_ff%BLOCK: raise RuntimeError('d_ff incompatível')
    nb=cfg.d_ff//BLOCK; captures=[None]*cfg.n_layers; handles=[]
    for li,block in enumerate(model.blocks):
        def hook(module,args,out,li=li): captures[li]=out.detach()
        handles.append(block.ffn_norm.register_forward_hook(hook))

    def collect(split,limit,batch=8):
        seq=load_sequences(split,limit); xs=[[] for _ in range(cfg.n_layers)]; ys=[[] for _ in range(cfg.n_layers)]
        for st in range(0,len(seq),batch):
            x=seq[st:st+batch].to(dev)
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16): model(x)
            for li,block in enumerate(model.blocks):
                with torch.no_grad():
                    h=captures[li].float(); feature=h.abs().mean(dim=1)
                    gu=F.linear(h,block.ffn.gate_up.weight.float()); gate,val=gu.chunk(2,dim=-1); mid=F.silu(gate)*val
                    energy=mid.view(h.size(0),h.size(1),nb,BLOCK).pow(2).mean(dim=(1,3))
                    xs[li].append(feature.detach().cpu()); ys[li].append(torch.log(energy+1e-8).detach().cpu())
                del h, feature, gu, gate, val, mid, energy
        return [(torch.cat(xs[i]),torch.cat(ys[i])) for i in range(cfg.n_layers)]

    train=collect('train',640); valid=collect('validation',160)
    matrices=[]; metrics=[]
    for li,((x,y),(xv,yv)) in enumerate(zip(train,valid)):
        # Ridge pequeno para estabilizar dimensoes correlacionadas.
        lam=1e-3
        xtx=x.T@x + lam*torch.eye(x.size(1)); xty=x.T@y
        w=torch.linalg.solve(xtx,xty)  # [d_model, blocks]
        pred=xv@w
        layer={'layer':li}
        for frac in (.5,.7,.8,.9,.95):
            k=max(1,int(round(nb*frac)))
            truth=torch.topk(yv,k,dim=1).indices; guess=torch.topk(pred,k,dim=1).indices
            overlap=[]
            for a,b in zip(truth,guess): overlap.append(len(set(a.tolist())&set(b.tolist()))/k)
            layer[f'top_{k}_recall_pct']=100*sum(overlap)/len(overlap)
        matrices.append(w.T.contiguous())
        metrics.append(layer); print(li,layer,flush=True)
    for h in handles:h.remove()
    torch.save({'block_size':BLOCK,'matrices':matrices,'config':cfg.to_dict(),'metrics':metrics},OUT)
    RESULT.write_text(json.dumps({'block_size':BLOCK,'train_examples':640,'validation_examples':160,'metrics':metrics},indent=2),encoding='utf-8')
    print('OUT='+str(OUT))
if __name__=='__main__':main()
