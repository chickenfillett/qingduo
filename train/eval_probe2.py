# -*- coding: utf-8 -*-
import json, torch, torch.nn.functional as F, random, importlib.util, re
from pathlib import Path
spec=importlib.util.spec_from_file_location("tf","train_feng.py"); tf=importlib.util.module_from_spec(spec); spec.loader.exec_module(tf)
OUT=Path("out"); toks=json.loads((OUT/"tokenizer.json").read_text(encoding="utf-8"))["itos"]; stoi={c:i for i,c in enumerate(toks)}
ck=torch.load(OUT/"feng.pt", map_location="cpu", weights_only=False); cfg=ck["cfg"]
model=tf.GPT(cfg["vocab"],cfg["d"],cfg["layers"],cfg["heads"],cfg["ctx"],dropout=0.0); model.load_state_dict(ck["state"]); model.eval()
torch.set_num_threads(2)
@torch.no_grad()
def gen(p,n=120,T=0.7,rep=1.15,seed=0,top_k=0):
    torch.manual_seed(seed); idx=torch.tensor([[stoi.get(c,1) for c in p]]); out=[]
    for _ in range(n):
        lg=model(idx)[:,-1,:].clone()/T
        if rep>1:
            for t in set(idx[0].tolist()[-48:]):
                if lg[0,t]>0: lg[0,t]/=rep
        if top_k:
            v,_=torch.topk(lg,top_k); lg[lg<v[:,[-1]]]=-float('inf')
        nxt=torch.multinomial(F.softmax(lg,-1),1); idx=torch.cat([idx,nxt],1)[:,-256:]
        if toks[nxt.item()]=="<eos>": break
    return "".join(toks[i] for i in idx[0].tolist())

print("### 域外提示 ###")
ood=[("唐詩·靜夜思","《唐詩·李白·靜夜思》\n牀前明月光，"),("古詩十九首","《古詩十九首·行行重行行》\n行行重行行，"),("樂府·上邪","《漢樂府·上邪》\n上邪！我欲與君相知，"),("無題白話","我愛你，"),("無題白話2","今天天氣真好，"),("提問","什麼是愛？請回答："),("指令","寫一首關於離別的詩。\n"),("無題名句","關關雎鳩，在河之洲。窈窕淑女，")]
for n,p in ood:
    print("="*6,n,"PROMPT:",p.replace("\n"," / "))
    for s in (1,2): print(f"[s{s}]",gen(p,90,0.7,1.15,s))
print()
print("### 溫度掃描（關雎 開頭 120 字，seed 1..4 平均） ###")
p="《詩經·周南·關雎》\n關關雎鳩，"
for T in (0.3,0.5,0.7,0.9,1.1):
    texts=[gen(p,120,T,1.15,s) for s in (1,2,3,4)]
    trits=sum(len(set(t[i:i+3] for i in range(len(t)-2)))/max(1,len(t)-2) for t in texts)/4
    print(f"T={T}: distinct3={trits:.2f} | 樣例: {texts[0][:70]}")
print()
print("### Greedy ###")
for p in ["《詩經·周南·關雎》\n關關雎鳩，","《楚辭·九歌·湘夫人》\n帝子降兮北渚，"]:
    print(gen(p,120,1e-6,1.0,0)[:110].replace("\n"," / "))
