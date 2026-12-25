#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 青鐸·雅 (ya.pt) 导出為瀏覽器端可用的 int8 權重分片 + 字表（含繁簡對照）。"""
import json, sys, struct
from pathlib import Path
import torch, zhconv
import importlib.util
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('t2', HERE / 'train_v2.py'); t2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t2)
OUT = HERE.parent / 'qingduo-web' / 'weights'; OUT.mkdir(parents=True, exist_ok=True)

ck = torch.load(HERE / 'out_ya' / 'ya.pt', map_location='cpu', weights_only=False)
cfg, S = ck['cfg'], ck['state']
d, L, H, ctx, V = cfg['d'], cfg['layers'], cfg['heads'], cfg['ctx'], cfg['vocab']
itos = json.load(open(HERE / 'out_v2' / 'tokenizer.json', encoding='utf-8'))['itos']
assert len(itos) == V

def q(w):
    w = w.float()
    mx = w.abs().amax(1).clamp_min(1e-8)
    s = mx / 127.0
    qq = torch.clamp(torch.round(w / s[:, None]), -127, 127).to(torch.int8)
    return qq, s

def dq(qq, s):
    return qq.float() * s[:, None]

shards = []
def wshard(name, qq, s):
    p = OUT / name
    p.write_bytes(qq.contiguous().numpy().tobytes() + s.float().contiguous().numpy().tobytes())
    shards.append(dict(file=name, bytes=p.stat().st_size))

qq, s = q(S['tok.weight']); wshard('s0_tok.bin', qq, s)
for i in range(L):
    b = f'blocks.{i}.'
    parts = []
    for nm in ['qkv.weight', 'proj.weight', 'fc1.weight', 'fc2.weight']:
        qq, s = q(S[b + nm]); parts.append((qq, s))
    with open(OUT / f's{i+1}_layer.bin', 'wb') as f:
        for qq, s in parts: f.write(qq.contiguous().numpy().tobytes()); f.write(s.float().contiguous().numpy().tobytes())
    shards.append(dict(file=f's{i+1}_layer.bin', bytes=(OUT / f's{i+1}_layer.bin').stat().st_size))
pos = S['pos.weight'].float().contiguous()
(OUT / f's{L+1}_pos.bin').write_bytes(pos.numpy().tobytes())
shards.append(dict(file=f's{L+1}_pos.bin', bytes=(OUT / f's{L+1}_pos.bin').stat().st_size))

# 字表 + 繁简對照（僅覆蓋字表內字符）
stoi = {c: i for i, c in enumerate(itos)}
s2t, t2s = {}, {}
for c in itos[3:]:
    sp = zhconv.convert(c, 'zh-cn')
    if len(sp) == 1 and sp != c:
        t2s[c] = sp
        if sp not in stoi: s2t[sp] = c
json.dump(dict(itos=itos, s2t=s2t, t2s=t2s, d=d, layers=L, heads=H, ctx=ctx, vocab=V, shards=shards),
          open(OUT / 'config.json', 'w', encoding='utf-8'), ensure_ascii=False)
total = sum(x['bytes'] for x in shards)
print('shards:', [(x['file'], round(x['bytes']/1024)) for x in shards], 'total KB', round(total/1024), 's2t', len(s2t), 't2s', len(t2s))

# ---- 量化誤差檢查 ----
m = t2.GPT(**cfg); m.load_state_dict(S); m.eval()
m2 = t2.GPT(**cfg)
S2 = dict(S)
qq, s = q(S['tok.weight']); S2['tok.weight'] = dq(qq, s); S2['head.weight'] = S2['tok.weight']
for i in range(L):
    for nm in ['qkv.weight', 'proj.weight', 'fc1.weight', 'fc2.weight']:
        k = f'blocks.{i}.{nm}'; qq, s = q(S[k]); S2[k] = dq(qq, s)
m2.load_state_dict(S2); m2.eval()

@torch.no_grad()
def greedy(model, prompt, n=60):
    idx = torch.tensor([[stoi.get(c, 1) for c in prompt]])
    out = []
    for _ in range(n):
        lg = model(idx[:, -model.ctx:])[0, -1]
        t = int(lg.argmax()); out.append(t)
        idx = torch.cat([idx, torch.tensor([[t]])], 1)
        if t == 2: break
    return out

@torch.no_grad()
def samp(model, prompt, seed=3, n=80, T=0.8, rep=1.15, topk=40):
    torch.manual_seed(seed); idx = torch.tensor([[stoi.get(c, 1) for c in prompt]])
    for _ in range(n):
        lg = model(idx[:, -model.ctx:])[0, -1].clone() / T
        for t in set(idx[0].tolist()[-48:]):
            if lg[t] > 0: lg[t] /= rep
        v, _ = lg.topk(topk); lg[lg < v[-1]] = -1e9
        t = int(torch.multinomial(torch.softmax(lg, -1), 1)); idx = torch.cat([idx, torch.tensor([[t]])], 1)
        if t == 2: break
    return "".join(itos[i] for i in idx[0].tolist())

for p in ["體裁：楚辭\n情境：悼亡傷逝\n", "體裁：古詩\n情境：山水自然\n", "蒹葭蒼蒼，白露為霜。"]:
    a, b = greedy(m, p), greedy(m2, p)
    k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    print(f'[greedy] prefix match {k}/{len(a)}  same={a==b}')
    print('  orig:', "".join(itos[i] for i in a)[:90].replace('\n', ' '))
print('sample after quant:', samp(m2, "體裁：楚辭\n情境：悼亡傷逝\n", 5)[:110])
