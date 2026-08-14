"""Mede o limite superior de sparsidade com seletores oracle.

Oracle attention usa o QK denso para escolher as melhores chaves; oracle FFN usa
a ativacao densa para escolher os blocos mais energeticos. Logo nao acelera, mas
responde se existe sparsidade aproveitavel antes de treinar/otimizar um roteador.
"""
import json
from pathlib import Path
import torch

from benchmark_dimensional_architecture import (
    load_inputs, load_config_and_state, collect_dense_reference, evaluate_variant
)
from dimensional_routing_transformer import RoutingConfig

BASE=Path(__file__).resolve().parent
OUT=BASE/'results'/'benchmark_dimensional_oracle_latest.json'

def main():
    device=torch.device('cuda'); examples=96; batch=4
    tokens,labels=load_inputs(examples); config,state=load_config_and_state()
    refs,dense=collect_dense_reference(config,state,tokens,labels,batch,device)
    variants=[
        ('attn_oracle_k32', RoutingConfig(attention_mode='oracle',global_k=32,ffn_block_size=128,moe_experts=5,moe_active_experts=5)),
        ('attn_oracle_k64', RoutingConfig(attention_mode='oracle',global_k=64,ffn_block_size=128,moe_experts=5,moe_active_experts=5)),
        ('attn_oracle_k96', RoutingConfig(attention_mode='oracle',global_k=96,ffn_block_size=128,moe_experts=5,moe_active_experts=5)),
        ('attn_oracle_k128', RoutingConfig(attention_mode='oracle',global_k=128,ffn_block_size=128,moe_experts=5,moe_active_experts=5)),
        ('ffn_oracle_50', RoutingConfig(ffn_mode='oracle',ffn_block_size=64,ffn_active_fraction=.50,moe_experts=5,moe_active_experts=5)),
        ('ffn_oracle_75', RoutingConfig(ffn_mode='oracle',ffn_block_size=64,ffn_active_fraction=.75,moe_experts=5,moe_active_experts=5)),
        ('ffn_oracle_90', RoutingConfig(ffn_mode='oracle',ffn_block_size=64,ffn_active_fraction=.90,moe_experts=5,moe_active_experts=5)),
        ('ffn_oracle_95', RoutingConfig(ffn_mode='oracle',ffn_block_size=64,ffn_active_fraction=.95,moe_experts=5,moe_active_experts=5)),
    ]
    rows=[dense]
    for name,cfg in variants:
        row=evaluate_variant(name,config,state,cfg,tokens,labels,refs,batch,device)
        row['ppl_change_pct']=100*(row['ppl']/dense['ppl']-1)
        rows.append(row)
        print(f"{name}: PPL {row['ppl']:.4f} ({row['ppl_change_pct']:+.2f}%) agree={row['top1_agreement_pct']:.2f}% attn={row['attention_selected_pct']:.1f}% ffn={row['ffn_active_pct']:.1f}%",flush=True)
    OUT.write_text(json.dumps({'examples':examples,'results':rows,'warning':'Oracle selectors compute dense activations/scores first; use only as sparsity upper bound.'},ensure_ascii=False,indent=2),encoding='utf-8')
    print('OUT='+str(OUT))
if __name__=='__main__':main()
