#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
青铎·风 v2 —— 字符级 GPT，在青铎语料 v2 终洗版（7,161 篇 / 约 70 万 token）上预训练；训练流不含标题，只学诗本身。

用法:
  python3 train_v2.py --steps 5000
输出（out_v2/）:
  tokenizer.json        字表（3 特殊符 + 7,491 字符）
  log.jsonl             每 20 步训练损失 + 每次验证的 val_loss
  ckpt_XXXX.pt          阶段检查点（含 cfg + opt 状态）
  ckpt_best.pt          验证集损失最低的检查点
  feng_v2.pt            最新权重
  samples.txt           每 eval_every 步的固定提示采样
"""
import argparse, json, math, random, time
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F

HERE = Path(__file__).resolve().parent
CORPUS = HERE.parent / "qingduo-corpus" / "v2" / "final"
PAD, UNK, EOS = 0, 1, 2
PROMPTS = [   # 無標題版：純詩句起頭
    "蒹葭蒼蒼，白露為霜。所謂伊人，",
    "帝子降兮北渚，目眇眇兮愁予。",
    "青青河邊草，綿綿思遠道。",
    "行行重行行，與君生別離。",
    "上邪！我欲與君相知，",
]

def label(r):
    return "·".join(p for p in [r["collection"], r.get("section", ""), r["title"]] if p)

def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]

class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__(); self.eps = eps
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

class Block(nn.Module):
    def __init__(self, d, nh, dropout):
        super().__init__()
        self.nh = nh; self.hd = d // nh
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.fc1 = nn.Linear(d, 4 * d, bias=False)
        self.fc2 = nn.Linear(4 * d, d, bias=False)
        self.drop = nn.Dropout(dropout)
    def forward(self, x):
        B, T, C = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).split(C, dim=-1)
        q = q.view(B, T, self.nh, self.hd).transpose(1, 2)
        k = k.view(B, T, self.nh, self.hd).transpose(1, 2)
        v = v.view(B, T, self.nh, self.hd).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.hd)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.drop(att)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.drop(self.proj(y))
        h = self.n2(x)
        x = x + self.drop(self.fc2(F.gelu(self.fc1(h))))
        return x

class GPT(nn.Module):
    def __init__(self, vocab, d=192, layers=4, heads=3, ctx=384, dropout=0.1):
        super().__init__()
        self.ctx = ctx
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([Block(d, heads, dropout) for _ in range(layers)])
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight
        self.apply(self._init)
    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
    def forward(self, idx):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))[None]
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))

def encode(recs, stoi, with_title=False):
    ids = []
    for r in recs:
        d = (f"《{label(r)}》\n" if with_title else "") + r["text"] + "\n"
        ids.extend(stoi.get(c, UNK) for c in d); ids.append(EOS)
    return ids

@torch.no_grad()
def val_loss(model, ids, args, n_win=48):
    model.eval()
    data = torch.tensor(ids, dtype=torch.long)
    g = torch.Generator().manual_seed(7)
    starts = torch.randint(0, len(ids) - args.seq - 1, (n_win,), generator=g)
    x = torch.stack([data[s:s + args.seq] for s in starts])
    y = torch.stack([data[s + 1:s + 1 + args.seq] for s in starts])
    ls = []
    for i in range(0, n_win, 12):
        lg = model(x[i:i + 12])
        ls.append(F.cross_entropy(lg.view(-1, len(model.tok.weight)), y[i:i + 12].view(-1), reduction="sum").item() / max(1, (i + 12 if i + 12 <= n_win else n_win) - i) / args.seq)
    return sum(ls) / len(ls)

@torch.no_grad()
def topk_acc(model, ids, vocab, args, n_win=24):
    model.eval(); data = torch.tensor(ids, dtype=torch.long); g = torch.Generator().manual_seed(9)
    starts = torch.randint(0, len(ids) - args.seq - 1, (n_win,), generator=g)
    x = torch.stack([data[s:s + args.seq] for s in starts]); y = torch.stack([data[s + 1:s + 1 + args.seq] for s in starts])
    lg = model(x)[:, -args.seq // 2:, :]  # 只看后半段
    yy = y[:, -args.seq // 2:]
    top5 = lg.topk(5, -1).indices
    return (top5[:, :, 0] == yy).float().mean().item(), (top5 == yy.unsqueeze(-1)).any(-1).float().mean().item()

@torch.no_grad()
def sample_text(model, itos, stoi, prompt, n=100, T=0.75, rep=1.15, seed=0):
    model.eval(); torch.manual_seed(seed)
    idx = torch.tensor([[stoi.get(c, UNK) for c in prompt]])
    for _ in range(n):
        lg = model(idx)[:, -1, :].clone() / T
        for t in set(idx[0].tolist()[-48:]):
            if lg[0, t] > 0: lg[0, t] /= rep
        nxt = torch.multinomial(F.softmax(lg, -1), 1)
        idx = torch.cat([idx, nxt], 1)[:, -model.ctx:]
    return "".join(itos[i] for i in idx[0].tolist())

def all_samples(model, itos, stoi):
    return "\n".join("PROMPT: " + p.replace("\n", " ") + "\n" + sample_text(model, itos, stoi, p, 90, 0.75, 1.15, 300 + i) + "\n" for i, p in enumerate(PROMPTS))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=384)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=3)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--min_lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--save_every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--init", type=str, default="")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--outdir", type=str, default=str(HERE / "out_v2"))
    args = ap.parse_args()

    OUT = Path(args.outdir); OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2); torch.manual_seed(args.seed); random.seed(args.seed)

    train_recs = read_jsonl(CORPUS / "train.jsonl"); val_recs = read_jsonl(CORPUS / "val.jsonl")
    tokf = OUT / "tokenizer.json"
    if tokf.exists():
        itos = json.loads(tokf.read_text(encoding="utf-8"))["itos"]
    else:
        s = "".join(r["text"] + "\n" for r in train_recs)   # 無標題：字表只含詩句字符
        chars = sorted(set(s), key=lambda c: (-s.count(c), c))
        itos = ["<pad>", "<unk>", "<eos>"] + chars
        tokf.write_text(json.dumps({"itos": itos}, ensure_ascii=False), encoding="utf-8")
    stoi = {c: i for i, c in enumerate(itos)}; V = len(itos)
    ids = encode(train_recs, stoi); vids = encode(val_recs, stoi)
    data = torch.tensor(ids, dtype=torch.long)
    print(f"train tokens={len(ids)} val tokens={len(vids)} vocab={V}", flush=True)

    model = GPT(V, args.d, args.layers, args.heads, args.seq, args.dropout)
    cfg = dict(vocab=V, d=args.d, layers=args.layers, heads=args.heads, ctx=args.seq)
    if args.init and Path(args.init).exists():
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state"]); print("resumed from", args.init, flush=True)
    print(f"params={sum(p.numel() for p in model.parameters()):,}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.wd)
    logf = (OUT / "log.jsonl").open("a", encoding="utf-8")
    best = 1e9; t0 = time.time(); la = 0.0; na = 0

    for step in range(1, args.steps + 1):
        lr = args.lr * step / args.warmup if step <= args.warmup else \
            args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * (step - args.warmup) / max(1, args.steps - args.warmup)))
        for g in opt.param_groups: g["lr"] = lr
        starts = [random.randint(0, len(ids) - args.seq - 1) for _ in range(args.batch)]
        x = torch.stack([data[s:s + args.seq] for s in starts]); y = torch.stack([data[s + 1:s + 1 + args.seq] for s in starts])
        model.train(); opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x).view(-1, V), y.view(-1)); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        la += loss.item(); na += 1
        gs = step + args.offset
        if step % 20 == 0 or step == 1:
            avg = la / na; la, na = 0.0, 0
            print(f"step {gs:5d} loss {avg:.4f} lr {lr:.6f} ppl {math.exp(avg):.2f} {time.time()-t0:.0f}s", flush=True)
            logf.write(json.dumps({"step": gs, "loss": round(avg, 4), "lr": round(lr, 6), "sec": round(time.time() - t0)}) + "\n"); logf.flush()
        if step % args.eval_every == 0 or step == args.steps:
            vl = val_loss(model, vids, args)
            a1, a5 = topk_acc(model, vids, V, args)
            smp = all_samples(model, itos, stoi)
            print(f"  >> eval step {gs}: val_loss {vl:.4f} val_ppl {math.exp(vl):.2f} top1 {a1:.3f} top5 {a5:.3f}\n{smp}", flush=True)
            logf.write(json.dumps({"step": gs, "val_loss": round(vl, 4), "val_ppl": round(math.exp(vl), 2), "top1": round(a1, 4), "top5": round(a5, 4)}) + "\n"); logf.flush()
            with (OUT / "samples.txt").open("a", encoding="utf-8") as f: f.write(f"\n===== step {gs} val_loss {vl:.4f} =====\n{smp}\n")
            if vl < best:
                best = vl
                torch.save({"cfg": cfg, "state": model.state_dict(), "step": gs, "val_loss": vl}, OUT / "ckpt_best.pt")
        if step % args.save_every == 0 or step == args.steps:
            torch.save({"cfg": cfg, "state": model.state_dict(), "step": gs, "val_loss": best}, OUT / f"ckpt_{gs:04d}.pt")
            torch.save({"cfg": cfg, "state": model.state_dict(), "step": gs}, OUT / "feng_v2.pt")
    logf.close(); print("done", round(time.time() - t0), "s; best val_loss", best)

if __name__ == "__main__":
    main()