# -*- coding: utf-8 -*-
"""青铎 · 后续训练 第 4 步：DPO（成对偏好：教师/规则选出的好稿 vs 同题差稿）。
β=0.1，加少量 chosen 的 NLL 防漂移；参考模型 = 起始策略（冻结）。
用法: python3 rlhf/train_dpo.py --init out_rlhf/raft/raft.pt --steps 200 --outdir out_rlhf/dpo"""
import argparse, json, math, random, time, sys, importlib.util, copy
from pathlib import Path
import torch, torch.nn.functional as F
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location('t2', ROOT / 'train_v2.py'); t2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t2)
GPT = t2.GPT
PAD, UNK, EOS = 0, 1, 2

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', default=str(ROOT / 'out_rlhf' / 'raft' / 'raft.pt'))
    ap.add_argument('--pairs', default=str(HERE / 'dpo_pairs.jsonl'))
    ap.add_argument('--steps', type=int, default=200); ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--lr', type=float, default=5e-5); ap.add_argument('--min_lr', type=float, default=1e-5)
    ap.add_argument('--warmup', type=int, default=20); ap.add_argument('--beta', type=float, default=0.1)
    ap.add_argument('--nll', type=float, default=0.05); ap.add_argument('--ctx', type=int, default=256)
    ap.add_argument('--seed', type=int, default=2028); ap.add_argument('--save_every', type=int, default=100)
    ap.add_argument('--outdir', default=str(ROOT / 'out_rlhf' / 'dpo'))
    args = ap.parse_args()
    OUT = Path(args.outdir); OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2); torch.manual_seed(args.seed); random.seed(args.seed)
    itos = json.load(open(ROOT / 'out_v2' / 'tokenizer.json', encoding='utf-8'))['itos']
    stoi = {c: i for i, c in enumerate(itos)}; V = len(itos)
    pairs = [json.loads(l) for l in open(args.pairs, encoding='utf-8')]
    P = []
    for it in pairs:
        ids = [stoi.get(c, UNK) for c in it['prompt']]; np_ = len(ids)
        for k in ('chosen', 'rejected'):
            seq = ids + [stoi.get(c, UNK) for c in it[k]] + [EOS]
            if len(seq) > args.ctx: seq = seq[:args.ctx]
            it['_' + k] = seq; it['_np'] = np_
        P.append(it)
    N = len(P); print('pairs', N, flush=True)

    ck = torch.load(args.init, map_location='cpu', weights_only=False)
    cfg = ck['cfg']
    policy = GPT(**cfg); policy.load_state_dict(ck['state'])
    ref = GPT(**cfg); ref.load_state_dict(ck['state']); ref.eval()

    def logps(model, seqs, nps):
        B = len(seqs); L = max(len(s) for s in seqs)
        x = torch.zeros(B, L, dtype=torch.long); m = torch.zeros(B, L - 1, dtype=torch.bool)
        for i, (s, n_p) in enumerate(zip(seqs, nps)):
            x[i, :len(s)] = torch.tensor(s, dtype=torch.long)
            m[i, n_p - 1:len(s) - 1] = True
        lg = model(x[:, :-1])
        lp = F.log_softmax(lg, -1).gather(-1, x[:, 1:].unsqueeze(-1)).squeeze(-1)
        return (lp * m).sum(-1), m.sum(-1).float()

    @torch.no_grad()
    def precompute_ref():
        rw = []; rl = []
        bs = 16
        for i in range(0, N, bs):
            blk = P[i:i + bs]
            a, _ = logps(ref, [b['_chosen'] for b in blk], [b['_np'] for b in blk])
            b_, _ = logps(ref, [b['_rejected'] for b in blk], [b['_np'] for b in blk])
            rw += a.tolist(); rl += b_.tolist()
        return rw, rl
    t0 = time.time(); ref_w, ref_l = precompute_ref(); print('ref logps done %.0fs' % (time.time() - t0), flush=True)

    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    logf = (OUT / 'log.jsonl').open('w', encoding='utf-8'); la = 0.0; na = 0; acc = 0.0; marg = 0.0
    for step in range(1, args.steps + 1):
        lr = args.lr * step / args.warmup if step <= args.warmup else \
            args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * (step - args.warmup) / max(1, args.steps - args.warmup)))
        for g in opt.param_groups: g['lr'] = lr
        idxs = random.sample(range(N), args.batch)
        blk = [P[i] for i in idxs]; nps = [b['_np'] for b in blk]
        lw, cw = logps(policy, [b['_chosen'] for b in blk], nps)
        ll, cl_ = logps(policy, [b['_rejected'] for b in blk], nps)
        rw = torch.tensor([ref_w[i] for i in idxs]); rl = torch.tensor([ref_l[i] for i in idxs])
        delta = args.beta * ((lw - rw) - (ll - rl))
        loss_dpo = -F.logsigmoid(delta).mean()
        loss_nll = -(lw / cw).mean()
        loss = loss_dpo + args.nll * loss_nll
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0); opt.step()
        la += loss.item(); na += 1; acc += (delta > 0).float().mean().item(); marg += delta.mean().item()
        if step % 10 == 0 or step == 1:
            print(f'step {step:4d} loss {la/na:.4f} acc {acc/na:.2f} margin {marg/na:.2f} {time.time()-t0:.0f}s', flush=True)
            logf.write(json.dumps({'step': step, 'loss': round(la / na, 4), 'acc': round(acc / na, 3), 'margin': round(marg / na, 3), 'lr': round(lr, 6)}) + '\n'); logf.flush()
            la = 0.0; na = 0; acc = 0.0; marg = 0.0
        if step % args.save_every == 0 or step == args.steps:
            torch.save({'cfg': cfg, 'state': policy.state_dict(), 'step': step}, OUT / 'dpo.pt')
            torch.save({'cfg': cfg, 'state': policy.state_dict(), 'step': step}, OUT / ('dpo_s%d.pt' % step))
    logf.close(); print('done', round(time.time() - t0), 's', flush=True)

if __name__ == '__main__':
    main()
