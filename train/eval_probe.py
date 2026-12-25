# -*- coding: utf-8 -*-
import json, torch, torch.nn.functional as F, random, importlib.util, sys
from pathlib import Path
spec=importlib.util.spec_from_file_location("tf","train_feng.py"); tf=importlib.util.module_from_spec(spec); spec.loader.exec_module(tf)
OUT=Path("out")
toks=json.loads((OUT/"tokenizer.json").read_text(encoding="utf-8"))["itos"]
stoi={c:i for i,c in enumerate(toks)}
ck=torch.load(OUT/"feng.pt", map_location="cpu", weights_only=False)
cfg=ck["cfg"]
model=tf.GPT(cfg["vocab"],cfg["d"],cfg["layers"],cfg["heads"],cfg["ctx"],dropout=0.0)
model.load_state_dict(ck["state"]); model.eval()

@torch.no_grad()
def gen(p, n=120, T=0.7, rep=1.15, seed=0, top_k=0):
    torch.manual_seed(seed)
    idx=torch.tensor([[stoi.get(c,1) for c in p]])
    for _ in range(n):
        lg=model(idx)[:,-1,:].clone()/T
        if rep>1:
            for t in set(idx[0].tolist()[-48:]):
                if lg[0,t]>0: lg[0,t]/=rep
        if top_k:
            v,_=torch.topk(lg,top_k); lg[lg<v[:,[-1]]]=-float('inf')
        nxt=torch.multinomial(F.softmax(lg,-1),1)
        idx=torch.cat([idx,nxt],1)[:,-256:]
    return "".join(toks[i] for i in idx[0].tolist())

prompts=[
 ("關雎","《詩經·周南·關雎》\n關關雎鳩，"),
 ("蒹葭","《詩經·秦風·蒹葭》\n蒹葭蒼蒼，"),
 ("子衿","《詩經·鄭風·子衿》\n青青子衿，"),
 ("擊鼓","《詩經·邶風·擊鼓》\n死生契闊，"),
 ("采薇","《詩經·小雅·采薇》\n昔我往矣，"),
 ("野有蔓草","《詩經·鄭風·野有蔓草》\n野有蔓草，"),
 ("風雨","《詩經·鄭風·風雨》\n風雨如晦，"),
 ("大車","《詩經·王風·大車》\n穀則異室，"),
 ("湘夫人","《楚辭·九歌·湘夫人》\n帝子降兮北渚，"),
 ("少司命","《楚辭·九歌·少司命》\n秋蘭兮麋蕪，"),
 ("山鬼","《楚辭·九歌·山鬼》\n若有人兮山之阿，"),
 ("離騷","《楚辭·離騷》\n帝高陽之苗裔兮，"),
 ("越人歌","《先秦古歌·古歌·越人歌》\n今夕何夕兮，"),
 ("烏鵲歌","《先秦古歌·古歌·烏鵲歌》\n仰飛鳥兮烏鳶。"),
]
out={}
for name,p in prompts:
    rs=[gen(p,120,0.7,1.15,s) for s in (1,2,3)]
    print("="*8,name); print("PROMPT:",p.replace("\n"," / "))
    for s,r in zip((1,2,3),rs): print(f"[seed{s}]",r)
    out[name]=rs
json.dump(out,open("out/probe_indist.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
