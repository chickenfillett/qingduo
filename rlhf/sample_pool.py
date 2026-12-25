# -*- coding: utf-8 -*-
"""青铎 · 后续训练 第 1 步：从当前 ya.pt 采样候选库（A 命题 + A2 起句）。"""
import json, re, sys, time
from pathlib import Path
import torch, importlib.util

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location('t2', ROOT / 'train_v2.py'); t2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t2)
GPT = t2.GPT
torch.set_num_threads(2)

A_PROMPTS = [
    ('詩經', '愛情相思'), ('詩經', '山水自然'), ('詩經', '征戍戰爭'), ('詩經', '飲酒'), ('詩經', '遊仙'), ('詩經', '述懷言志'), ('詩經', '離別'), ('詩經', '閨怨美人'),
    ('楚辭', '悼亡傷逝'), ('楚辭', '述懷言志'), ('楚辭', '山水自然'), ('楚辭', '思鄉行役'), ('楚辭', '愛情相思'),
    ('樂府', '山水自然'), ('樂府', '述懷言志'), ('樂府', '思鄉行役'), ('樂府', '愛情相思'),
    ('古詩', '山水自然'), ('古詩', '遊仙'), ('古詩', '宴樂頌贊'), ('古詩', '述懷言志'), ('古詩', '征戍戰爭'),
    ('歌謠', '述懷言志'), ('歌謠', '宴樂頌贊'), ('歌謠', '離別'), ('歌謠', '悼亡傷逝'), ('歌謠', '愛情相思'), ('歌謠', '節令'), ('歌謠', '山水自然'),
]
A2_PROMPTS = [
    ('古詩', '山水自然', '行行重行行，'),
    ('古詩', '述懷言志', '人生天地間，'),
    ('古詩', '征戍戰爭', '青青河邊草，'),
    ('樂府', '愛情相思', '江南可採蓮，'),
    ('詩經', '愛情相思', '蒹葭蒼蒼，白露為霜。'),
    ('楚辭', '山水自然', '秋風起兮白雲飛，'),
    ('楚辭', '愛情相思', '帝子降兮北渚，'),
    ('歌謠', '述懷言志', '日出而作，'),
]

@torch.no_grad()
def gen(model, itos, stoi, prompt, n=150, T=0.8, rep=1.15, topk=40, seed=0):
    torch.manual_seed(seed)
    ids = [stoi.get(c, 1) for c in prompt]; idx = torch.tensor([ids], dtype=torch.long)
    eos = False; out = []
    for _ in range(n):
        lg = model(idx[:, -model.ctx:])[:, -1, :].clone() / T
        for t in set(idx[0].tolist()[-48:]):
            if lg[0, t] > 0: lg[0, t] /= rep
        v, _ = lg.topk(topk); lg[lg < v[:, -1:]] = -1e9
        nid = torch.multinomial(torch.softmax(lg, -1), 1)
        if nid.item() == 2: eos = True; break
        idx = torch.cat([idx, nid], 1); out.append(itos[nid.item()])
    return ''.join(out), eos

def main():
    n_seeds_a = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    n_seeds_a2 = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    itos = json.load(open(ROOT / 'out_v2' / 'tokenizer.json', encoding='utf-8'))['itos']
    stoi = {c: i for i, c in enumerate(itos)}
    ck = torch.load(ROOT / 'out_ya' / 'ya.pt', map_location='cpu', weights_only=False)
    model = GPT(**ck['cfg']); model.load_state_dict(ck['state']); model.eval()
    print('loaded ya.pt step', ck.get('step'), flush=True)
    out = (HERE / 'pool.jsonl').open('w', encoding='utf-8')
    t0 = time.time(); N = 0
    for gi, (g, th) in enumerate(A_PROMPTS):
        prompt = f'體裁：{g}\n情境：{th}\n'
        for sd in range(n_seeds_a):
            seed = 100000 + gi * 1000 + sd
            txt, eos = gen(model, itos, stoi, prompt, n=150, seed=seed)
            out.write(json.dumps(dict(mode='A', genre=g, theme=th, prompt=prompt, seed=seed, eos=eos, text=txt), ensure_ascii=False) + '\n')
            N += 1
        out.flush()
        print(f'[A] {gi+1}/{len(A_PROMPTS)} {g}·{th}  {N} 条  {time.time()-t0:.0f}s', flush=True)
    for gi, (g, th, head) in enumerate(A2_PROMPTS):
        prompt = f'體裁：{g}\n情境：{th}\n{head}'
        for sd in range(n_seeds_a2):
            seed = 200000 + gi * 1000 + sd
            txt, eos = gen(model, itos, stoi, prompt, n=130, seed=seed)
            out.write(json.dumps(dict(mode='A2', genre=g, theme=th, prompt=prompt, head=head, seed=seed, eos=eos, text=txt), ensure_ascii=False) + '\n')
            N += 1
        out.flush()
        print(f'[A2] {gi+1}/{len(A2_PROMPTS)} {g}·{th} {head}  {N} 条  {time.time()-t0:.0f}s', flush=True)
    out.close(); print('done', N, 'samples', round(time.time() - t0), 's', flush=True)

if __name__ == '__main__':
    main()
