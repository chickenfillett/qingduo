# -*- coding: utf-8 -*-
"""青铎 · 后续训练 第 3 步：RAFT —— 把「规则 + 教师」都认可的最优样本混回 SFT 再训（防遗忘：混原 SFT）。
用法: python3 rlhf/train_raft.py --steps 250 --p_raft 0.35 --lr 6e-5 --outdir out_rlhf/raft"""
import argparse, json, math, random, time, sys, importlib.util
from pathlib import Path
import torch, torch.nn.functional as F
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location('t2', ROOT / 'train_v2.py'); t2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t2)
spec2 = importlib.util.spec_from_file_location('ty', ROOT / 'train_ya.py'); ty = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(ty)
GPT = t2.GPT
YA = ROOT.parent / 'qingduo-corpus' / 'v2' / 'ya'
PAD, UNK, EOS = 0, 1, 2

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', default=str(ROOT / 'out_ya' / 'ya.pt'))
    ap.add_argument('--raft', default=str(HERE / 'raft_sft.jsonl'))
    ap.add_argument('--steps', type=int, default=250); ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--seq', type=int, default=256); ap.add_argument('--lr', type=float, default=6e-5)
    ap.add_argument('--min_lr', type=float, default=1.5e-5); ap.add_argument('--warmup', type=int, default=30)
    ap.add_argument('--wd', type=float, default=0.05); ap.add_argument('--p_raft', type=float, default=0.35)
    ap.add_argument('--eval_every', type=int, default=50); ap.add_argument('--seed', type=int, default=2027)
    ap.add_argument('--outdir', default=str(ROOT / 'out_rlhf' / 'raft'))
    args = ap.parse_args()
    OUT = Path(args.outdir); OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2); torch.manual_seed(args.seed); random.seed(args.seed)
    itos = json.load(open(ROOT / 'out_v2' / 'tokenizer.json', encoding='utf-8'))['itos']
    stoi = {c: i for i, c in enumerate(itos)}; V = len(itos)
    ck = torch.load(args.init, map_location='cpu', weights_only=False)
    model = GPT(**ck['cfg']); model.load_state_dict(ck['state']); cfg = ck['cfg']
    print('init', args.init, 'step', ck.get('step'), 'val', ck.get('val_loss'), flush=True)
    tr = ty.load_items(stoi, YA / 'sft_train.jsonl', args.seq); va = ty.load_items(stoi, YA / 'sft_val.jsonl', args.seq)
    rf = ty.load_items(stoi, args.raft, args.seq)
    print('base windows', len(tr), 'raft windows', len(rf), 'val', len(va), flush=True)
    by_genre = {}
    for i, w in enumerate(tr):
        if w['mode'] in ('A', 'A2', 'A2x'): by_genre.setdefault(w['genre'], []).append(i)
    genres = list(by_genre)
    def pick():
        if random.random() < args.p_raft:
            return ('raft', random.randrange(len(rf)))
        if genres and random.random() < 0.5:
            return ('base', random.choice(by_genre[random.choice(genres)]))
        return ('base', random.randrange(len(tr)))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.wd)
    logf = (OUT / 'log.jsonl').open('w', encoding='utf-8'); best = 1e9; t0 = time.time(); la = 0.0; na = 0
    for step in range(1, args.steps + 1):
        lr = args.lr * step / args.warmup if step <= args.warmup else \
            args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * (step - args.warmup) / max(1, args.steps - args.warmup)))
        for g in opt.param_groups: g['lr'] = lr
        picks = [pick() for _ in range(args.batch)]
        srcs = [p[0] for p in picks]; idxs = [p[1] for p in picks]
        # 组装 batch（base 与 raft 可能来自不同窗口表：分别建再拼）
        xb = []; yb = []
        for src, i in picks:
            w = (rf if src == 'raft' else tr)[i]
            sgm = w['seg']; n = len(sgm) - 1
            x = [PAD] * args.seq; y = [-100] * args.seq
            for j in range(n): x[j] = sgm[j]
            for j in range(n):
                yy = sgm[j + 1]
                if j >= w['np'] - 1: y[j] = yy
            xb.append(x); yb.append(y)
        x = torch.tensor(xb, dtype=torch.long); y = torch.tensor(yb, dtype=torch.long)
        model.train(); opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1), ignore_index=-100)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        la += loss.item(); na += 1
        if step % 20 == 0 or step == 1:
            avg = la / na; la, na = 0.0, 0
            print(f'step {step:4d} loss {avg:.4f} lr {lr:.6f} {time.time()-t0:.0f}s', flush=True)
            logf.write(json.dumps({'step': step, 'loss': round(avg, 4), 'lr': round(lr, 6), 'sec': round(time.time() - t0)}) + '\n'); logf.flush()
        if step % args.eval_every == 0 or step == args.steps:
            vl = ty.val_loss(model, va, args.seq)
            print(f'  >> eval {step}: val_loss {vl:.4f}', flush=True)
            logf.write(json.dumps({'step': step, 'val_loss': round(vl, 4)}) + '\n'); logf.flush()
            if vl < best:
                best = vl; torch.save({'cfg': cfg, 'state': model.state_dict(), 'step': step, 'val_loss': vl}, OUT / 'raft_best.pt')
        if step % 100 == 0 or step == args.steps:
            torch.save({'cfg': cfg, 'state': model.state_dict(), 'step': step}, OUT / 'raft.pt')
    logf.close(); print('done', round(time.time() - t0), 's; best val', best, flush=True)

if __name__ == '__main__':
    main()
