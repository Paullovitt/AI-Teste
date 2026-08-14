import json
from pathlib import Path
import torch
from benchmark_dimensional_architecture import load_inputs, load_config_and_state, collect_dense_reference, evaluate_variant
from dimensional_routing_transformer import RoutingConfig
BASE=Path(__file__).resolve().parent; OUT=BASE/'results'/'benchmark_kv_block_router_latest.json'
def main():
    dev=torch.device('cuda'); examples=96; bs=4
    x,y=load_inputs(examples); cfg,state=load_config_and_state(); refs,dense=collect_dense_reference(cfg,state,x,y,bs,dev)
    variants=[]
    for local,blocks,block_size in [(32,8,4),(32,16,4),(64,8,4),(64,16,4),(32,8,8),(64,8,8)]:
        variants.append((f'block_router_l{local}_b{blocks}_s{block_size}',RoutingConfig(attention_mode='block_router',local_window=local,attention_block_size=block_size,attention_global_blocks=blocks,ffn_block_size=128,moe_experts=5,moe_active_experts=5)))
    rows=[]
    for name,r in variants:
        row=evaluate_variant(name,cfg,state,r,x,y,refs,bs,dev); row['ppl_change_pct']=100*(row['ppl']/dense['ppl']-1); row['throughput_change_pct']=100*(row['target_tokens_s']/dense['target_tokens_s']-1); rows.append(row)
        print(f"{name}: ppl={row['ppl']:.4f} {row['ppl_change_pct']:+.2f}% agree={row['top1_agreement_pct']:.2f}% attn={row['attention_selected_pct']:.1f}% tok/s={row['target_tokens_s']:.0f} ({row['throughput_change_pct']:+.1f}%)",flush=True)
    OUT.write_text(json.dumps({'dense':dense,'results':rows,'note':'Hierarchical KV router: local dense window + top old K-blocks selected by Q dot K-centroid.'},ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
