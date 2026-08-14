import json
from pathlib import Path
import torch
from benchmark_dimensional_architecture import load_inputs, load_config_and_state, collect_dense_reference, evaluate_variant
from dimensional_routing_transformer import RoutingConfig
BASE=Path(__file__).resolve().parent; OUT=BASE/'results'/'benchmark_kv_router_dimensions_latest.json'
def main():
    dev=torch.device('cuda'); x,y=load_inputs(96); cfg,state=load_config_and_state(); refs,dense=collect_dense_reference(cfg,state,x,y,4,dev); rows=[]
    for block_size,local,blocks in [(8,32,8),(4,32,16)]:
        for dims in (8,16,32,0):
            name=f'kv_s{block_size}_l{local}_b{blocks}_d{dims or 64}'
            rc=RoutingConfig(attention_mode='block_router',local_window=local,attention_block_size=block_size,attention_global_blocks=blocks,router_dimensions=dims,ffn_block_size=128,moe_experts=5,moe_active_experts=5)
            r=evaluate_variant(name,cfg,state,rc,x,y,refs,4,dev); r['ppl_change_pct']=100*(r['ppl']/dense['ppl']-1); rows.append(r)
            print(f"{name}: PPL {r['ppl']:.4f} {r['ppl_change_pct']:+.2f}% agree={r['top1_agreement_pct']:.2f}% attn={r['attention_selected_pct']:.1f}% router-dim={r['router_dimension_pct']:.1f}%",flush=True)
    OUT.write_text(json.dumps({'dense':dense,'results':rows},ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
