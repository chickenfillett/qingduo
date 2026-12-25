# -*- coding: utf-8 -*-
import json, torch, torch.nn.functional as F, random, importlib.util, re, collections
from pathlib import Path
spec=importlib.util.spec_from_file_location("tf","train_feng.py"); tf=importlib.util.module_from_spec(spec); spec.loader.exec_module(tf)
OUT=Path("out"); toks=json.loads((OUT/"tokenizer.json").read_text(encoding="utf-8"))["itos"]; stoi={c:i for i,c in enumerate(toks)}
ck=torch.load(OUT/"feng.pt", map_location="cpu", weights_only=False); cfg=ck["cfg"]
model=tf.GPT(cfg["vocab"],cfg["d"],cfg["layers"],cfg["heads"],cfg["ctx"],dropout=0.0); model.load_state_dict(ck["state"]); model.eval()
torch.set_num_threads(2)
recs=[json.loads(l) for l in open('../qingduo-corpus/clean/preqin_poetry.jsonl',encoding='utf-8')]
# 重建训练流文本（标题化 + 正文）
docs=[f"《{r['collection']}·{r['section'] or r['book'] or ''}·{r['title']}》\n{r['text'].strip()}" for r in recs]
stream="\n".join(docs)
ids=[stoi.get(c,1) for c in stream]
data=torch.tensor(ids)
# 1) 下一位字 top1/top5 准确率（老师强制，取每篇题头+前12字之后 40 字）
@torch.no_grad()
def acc_for(nxt):
    t1=t5=tot=0
    for r in recs[:200]:
        s=f"《{r['collection']}·{r['section'] or r['book'] or ''}·{r['title']}》\n{r['text'].strip()[:12]}"
        cur=[stoi.get(c,1) for c in s]
        for ch in r['text'].strip()[12:12+nxt]:
            x=torch.tensor([cur[-256:]]); lg=model(x)[0,-1]
            top=torch.topk(lg,5).indices.tolist(); g=stoi.get(ch,1)
            t1+= (top[0]==g); t5+= (g in top); tot+=1; cur.append(g)
    return t1/tot,t5/tot
print("top1 / top5 下一字命中率:", [round(x,3) for x in acc_for(40)])
# 2) 生成样本的 n-gram 记忆度
@torch.no_grad()
def gen(p,n=120,T=0.7,rep=1.15,seed=0):
    torch.manual_seed(seed); idx=torch.tensor([[stoi.get(c,1) for c in p]]); txt=p
    for _ in range(n):
        lg=model(idx)[:,-1,:].clone()/T
        if rep>1:
            for t in set(idx[0].tolist()[-48:]):
                if lg[0,t]>0: lg[0,t]/=rep
        nxt=torch.multinomial(F.softmax(lg,-1),1); idx=torch.cat([idx,nxt],1)[:,-256:]
        c=toks[nxt.item()]; txt+=c
    return txt
prompts=["《詩經·周南·關雎》\n關關雎鳩，","《詩經·秦風·蒹葭》\n蒹葭蒼蒼，","《詩經·鄭風·子衿》\n青青子衿，","《詩經·鄭風·野有蔓草》\n野有蔓草，","《詩經·小雅·采薇》\n昔我往矣，","《楚辭·九歌·湘夫人》\n帝子降兮北渚，","《楚辭·九歌·少司命》\n秋蘭兮麋蕪，","《楚辭·九歌·山鬼》\n若有人兮山之阿，","《楚辭·離騷》\n帝高陽之苗裔兮，","《先秦古歌·古歌·越人歌》\n今夕何夕兮，"]
for n in (4,6,8,12):
    grams=set(stream[i:i+n] for i in range(len(stream)-n+1))
    hits=tot=0
    for p in prompts:
        for s in (1,2,3):
            t=gen(p,120,0.7,1.15,s)[len(p):]
            for i in range(len(t)-n+1):
                tot+=1; hits+= (t[i:i+n] in grams)
    print(f"{n}-gram 在语料中出现的比例: {hits/tot:.2%}")
# 3) 标题幻觉率
titles=set(f"《{r['collection']}·{r['section'] or r['book'] or ''}·{r['title']}》" for r in recs)
real=hall=tot=0
for p in prompts:
    for s in (1,2,3):
        t=gen(p,120,0.7,1.15,s)[len(p):]
        for m in re.findall(r"《[^《》]{1,40}》",t):
            tot+=1; real+= m in titles; hall+= m not in titles
print(f"生成标题总数 {tot}, 语料中真实存在 {real} ({real/max(1,tot):.1%}), 幻觉/串拼 {hall} ({hall/max(1,tot):.1%})")
# 4) 重复度：相邻重复字 / 最长同字连串
import statistics
runs=[]; eos=0
for p in prompts:
    for s in (1,2,3):
        t=gen(p,200,0.7,1.15,s)[len(p):]
        eos+=t.count("<eos>")
        mx=1;c=1
        for i in range(1,len(t)):
            c=c+1 if t[i]==t[i-1] else 1; mx=max(mx,c)
        runs.append(mx)
print("200字生成中 <eos> 平均个数:",round(eos/30,2)," 最长同字连串(中位/最大):",statistics.median(runs),max(runs))
print("sample 200字输出:", gen(prompts[0],200,0.7,1.15,1)[len(prompts[0]):][:200])
