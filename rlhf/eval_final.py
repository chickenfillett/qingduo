# -*- coding: utf-8 -*-
"""青铎 · 后续训练 第 5 步：固定题面复评（base vs RAFT vs DPO），规则判官同一把尺。
用法: python3 rlhf/eval_final.py --models base=out_ya/ya.pt,raft=out_rlhf/raft/raft.pt,dpo=out_rlhf/dpo/dpo.pt"""
import argparse, json, sys, time, importlib.util, statistics
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
spec = importlib.util.spec_from_file_location('sp', HERE / 'sample_pool.py'); sp = importlib.util.module_from_spec(spec); spec.loader.exec_module(sp)
spec2 = importlib.util.spec_from_file_location('jr', HERE / 'judge_rules.py'); jr = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(jr)
spec3 = importlib.util.spec_from_file_location('t2', ROOT / 'train_v2.py'); t2 = importlib.util.module_from_spec(spec3); spec3.loader.exec_module(t2)
torch.set_num_threads(2)

def eval_one(tag, path, itos, stoi, seeds=(77001, 77002)):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = t2.GPT(**ck['cfg']); m.load_state_dict(ck['state']); m.eval()
    rows = []; t0 = time.time()
    for gi, (g, th) in enumerate(sp.A_PROMPTS):
        prompt = f'體裁：{g}\n情境：{th}\n'
        for k, sd in enumerate(seeds):
            txt, eos = sp.gen(m, itos, stoi, prompt, n=150, seed=sd + gi * 31)
            r = jr.judge(dict(genre=g, theme=th, text=txt, eos=eos)); r.update(genre=g, theme=th, mode='A', seed=sd, text=txt); rows.append(r)
    for gi, (g, th, head) in enumerate(sp.A2_PROMPTS):
        prompt = f'體裁：{g}\n情境：{th}\n{head}'
        for k, sd in enumerate(seeds):
            txt, eos = sp.gen(m, itos, stoi, prompt, n=130, seed=sd + 50 + gi * 31)
            r = jr.judge(dict(genre=g, theme=th, text=txt, eos=eos)); r.update(genre=g, theme=th, mode='A2', seed=sd, text=txt); rows.append(r)
    agg = {
        'model': tag, 'n': len(rows),
        'rule_mean': round(statistics.mean(r['rule'] for r in rows), 3),
        'rule_median': round(statistics.median(r['rule'] for r in rows), 3),
        'bad_rate(<3.5)': round(sum(1 for r in rows if r['rule'] < 3.5) / len(rows), 3),
        'eos%': round(100 * sum(r['eos'] for r in rows) / len(rows), 1),
        'len_mean': round(statistics.mean(r['n'] for r in rows), 1),
        'style_mean': round(statistics.mean(r['style'] for r in rows), 3),
        'hint_mean': round(statistics.mean(r['hint'] for r in rows), 3),
        'distinct_mean': round(statistics.mean(r['distinct'] for r in rows), 3),
        'leak%': round(100 * sum(r['leak'] for r in rows) / len(rows), 1),
        'chu_low%': round(100 * sum(r['chu_low'] for r in rows) / len(rows), 1),
        'frag_mean': round(statistics.mean(r['frag'] for r in rows), 3),
        'sec': round(time.time() - t0),
    }
    return agg, rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default='base=out_ya/ya.pt,raft=out_rlhf/raft/raft.pt,dpo=out_rlhf/dpo/dpo.pt')
    ap.add_argument('--out', default=str(ROOT / 'out_rlhf' / 'eval_final.json'))
    args = ap.parse_args()
    itos = json.load(open(ROOT / 'out_v2' / 'tokenizer.json', encoding='utf-8'))['itos']; stoi = {c: i for i, c in enumerate(itos)}
    allr = {}
    for spec_ in args.models.split(','):
        tag, path = spec_.split('=', 1)
        if not Path(path).exists(): print('skip missing', path); continue
        agg, rows = eval_one(tag, str(ROOT / path), itos, stoi)
        allr[tag] = rows
        print(json.dumps(agg, ensure_ascii=False), flush=True)
    json.dump(allr, open(args.out, 'w', encoding='utf-8'), ensure_ascii=False)
    # 分体裁/模式
    print('\n== 分体裁 rule_mean ==')
    for tag, rows in allr.items():
        gs = sorted(set(r['genre'] for r in rows))
        print(tag, {g: round(statistics.mean(r['rule'] for r in rows if r['genre'] == g), 2) for g in gs},
              '| A2', round(statistics.mean(r['rule'] for r in rows if r['mode'] == 'A2'), 2))

if __name__ == '__main__':
    main()
