# -*- coding: utf-8 -*-
"""多样本复评：每个题面采 K 个种子，报规则分均值 / 差稿率 / best-of-K（推理端挑选）估算。
用法: python3 rlhf/eval_multi.py --models base=out_ya/ya.pt,k=out_rlhf/xxx.pt --seeds 77001,77002,77003,77004 --out out_rlhf/eval_multi.json"""
import argparse, json, statistics, time, importlib.util, sys
from pathlib import Path
from collections import defaultdict
import torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
spec = importlib.util.spec_from_file_location('sp', HERE / 'sample_pool.py'); sp = importlib.util.module_from_spec(spec); spec.loader.exec_module(sp)
spec2 = importlib.util.spec_from_file_location('jr', HERE / 'judge_rules.py'); jr = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(jr)
spec3 = importlib.util.spec_from_file_location('t2', ROOT / 'train_v2.py'); t2 = importlib.util.module_from_spec(spec3); spec3.loader.exec_module(t2)
torch.set_num_threads(2)

def run(tag, path, itos, stoi, seeds):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = t2.GPT(**ck['cfg']); m.load_state_dict(ck['state']); m.eval()
    rows = []; t0 = time.time()
    for gi, (g, th) in enumerate(sp.A_PROMPTS):
        prompt = f'體裁：{g}\n情境：{th}\n'
        for sd in seeds:
            txt, eos = sp.gen(m, itos, stoi, prompt, n=150, seed=sd + gi * 31)
            r = jr.judge(dict(genre=g, theme=th, text=txt, eos=eos)); r.update(genre=g, theme=th, mode='A', seed=sd, text=txt); rows.append(r)
    for gi, (g, th, head) in enumerate(sp.A2_PROMPTS):
        prompt = f'體裁：{g}\n情境：{th}\n{head}'
        for sd in seeds:
            txt, eos = sp.gen(m, itos, stoi, prompt, n=130, seed=sd + 50 + gi * 31)
            r = jr.judge(dict(genre=g, theme=th, text=txt, eos=eos)); r.update(genre=g, theme=th, mode='A2', seed=sd, text=txt); rows.append(r)
    grp = defaultdict(list)
    for r in rows: grp[(r['genre'], r['theme'], r['mode'])].append(r['rule'])
    agg = dict(model=tag, step=ck.get('step'), n=len(rows),
               rule_mean=round(statistics.mean(r['rule'] for r in rows), 3),
               bad_rate=round(sum(1 for r in rows if r['rule'] < 3.5) / len(rows), 3),
               eos=round(sum(1 for r in rows if r['eos']) / len(rows), 3),
               len_mean=round(statistics.mean(r['n'] for r in rows), 1),
               style=round(statistics.mean(r['style'] for r in rows), 3),
               hint=round(statistics.mean(r['hint'] for r in rows), 3),
               leak=round(sum(r['leak'] for r in rows) / len(rows), 3),
               chu_low=round(sum(r['chu_low'] for r in rows) / len(rows), 3),
               selK=round(statistics.mean(max(v) for v in grp.values()), 3),
               selK_bad=round(sum(1 for v in grp.values() if max(v) < 3.5) / len(grp), 3),
               by_genre={g: round(statistics.mean(r['rule'] for r in rows if r['genre'] == g), 2) for g in sorted(set(r['genre'] for r in rows))},
               sec=round(time.time() - t0))
    return agg, rows

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', required=True)
    ap.add_argument('--seeds', default='77001,77002,77003,77004')
    ap.add_argument('--out', default=str(ROOT / 'out_rlhf' / 'eval_multi.json'))
    a = ap.parse_args()
    itos = json.load(open(ROOT / 'out_v2' / 'tokenizer.json', encoding='utf-8'))['itos']; stoi = {c: i for i, c in enumerate(itos)}
    seeds = [int(s) for s in a.seeds.split(',')]
    allr = {}
    for spec_ in a.models.split(','):
        tag, path = spec_.split('=', 1)
        if not Path(ROOT / path).exists(): print('skip', path); continue
        agg, rows = run(tag, str(ROOT / path), itos, stoi, seeds)
        print(json.dumps(agg, ensure_ascii=False), flush=True)
        allr[tag] = agg
    json.dump(allr, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
