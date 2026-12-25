#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
青铎·风 —— 字符级 GPT，在《詩經》《楚辭》《先秦古歌》《秦詩》全量语料上预训练。

用法:
  python3 train_feng.py --steps 800 --batch 16 --seq 256
输出:
  out/tokenizer.json   字表（4,527 = 3 个特殊符 + 4,524 字符）
  out/log.jsonl        训练日志
  out/ckpt_XXXX.pt     阶段检查点
  out/feng.pt          最终权重
  out/samples.txt      样例
"""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
CORPUS = HERE.parent / "qingduo-corpus" / "clean" / "preqin_poetry.jsonl"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

PAD, UNK, EOS = 0, 1, 2


# ---------------------------------------------------------------- data
def label(r):
    return "·".join(p for p in [r["collection"], r.get("section", ""), r["title"]] if p)


def load_data():
    recs = [json.loads(l) for l in CORPUS.open(encoding="utf-8")]
    docs = [f"《{label(r)}》\n{r['text']}" for r in recs]
    stream = "\n".join(docs)  # 篇与篇之间用换行（EOS 在编码时插）
    tokf = OUT / "tokenizer.json"
    if tokf.exists():
        itos = json.loads(tokf.read_text(encoding="utf-8"))["itos"]
    else:
        # 排序必须确定：先按字频降序，同频按码位
        chars = sorted(set(stream), key=lambda c: (-stream.count(c), c))
        itos = ["<pad>", "<unk>", "<eos>"] + chars
    stoi = {c: i for i, c in enumerate(itos)}
    ids = []
    for d in docs:
        ids.extend(stoi[c] for c in d)
        ids.append(EOS)
    return ids, itos, stoi


# ---------------------------------------------------------------- model
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class Block(nn.Module):
    def __init__(self, d, nh, dropout):
        super().__init__()
        self.nh = nh
        self.hd = d // nh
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
        y = self.proj(y)
        x = x + self.drop(y)

        h = self.n2(x)
        x = x + self.drop(self.fc2(F.gelu(self.fc1(h))))
        return x


class GPT(nn.Module):
    def __init__(self, vocab, d=128, layers=3, heads=2, ctx=256, dropout=0.15):
        super().__init__()
        self.ctx = ctx
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([Block(d, heads, dropout) for _ in range(layers)])
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight  # tied
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))[None]
        x = F.dropout(x, training=self.training, p=0.1)
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))


# ---------------------------------------------------------------- train
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min_lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--save_every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--init", type=str, default="")
    ap.add_argument("--offset", type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    ids, itos, stoi = load_data()
    (OUT / "tokenizer.json").write_text(json.dumps({"itos": itos}, ensure_ascii=False), encoding="utf-8")
    V = len(itos)
    data = torch.tensor(ids, dtype=torch.long)
    print(f"tokens={len(ids)} vocab={V}")

    model = GPT(V, d=128, layers=3, heads=2, ctx=args.seq, dropout=args.dropout)
    if args.init and Path(args.init).exists():
        ck = torch.load(args.init, map_location="cpu")
        model.load_state_dict(ck["state"])
        print("resumed from", args.init)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"params={nparam:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.wd)

    # 预切片：所有可能的窗口（步长 1）太多，改为每 epoch 随机抽起点
    logf = (OUT / "log.jsonl").open("a", encoding="utf-8")
    t0 = time.time()
    loss_acc, n_acc = 0.0, 0
    for step in range(1, args.steps + 1):
        # lr schedule
        if step <= args.warmup:
            lr = args.lr * step / args.warmup
        else:
            prog = (step - args.warmup) / max(1, args.steps - args.warmup)
            lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = lr

        # batch: random windows from the stream
        starts = [random.randint(0, len(ids) - args.seq - 1) for _ in range(args.batch)]
        x = torch.stack([data[s:s + args.seq] for s in starts])
        y = torch.stack([data[s + 1:s + 1 + args.seq] for s in starts])

        model.train()
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, V), y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        loss_acc += loss.item()
        n_acc += 1

        gstep = step + args.offset
        if step % 20 == 0 or step == 1:
            avg = loss_acc / n_acc
            print(f"step {gstep:5d} loss {avg:.4f} lr {lr:.6f} ppl {math.exp(avg):.2f} {time.time()-t0:.0f}s", flush=True)
            logf.write(json.dumps({"step": gstep, "loss": avg, "lr": lr, "sec": round(time.time() - t0, 1)}, ensure_ascii=False) + "\n")
            logf.flush()
            loss_acc, n_acc = 0.0, 0

        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                samples = generate_samples(model, itos, stoi, args.seq)
            with (OUT / "samples.txt").open("a", encoding="utf-8") as f:
                f.write(f"\n===== step {gstep} =====\n" + samples + "\n")
            print(samples, flush=True)

        if step % args.save_every == 0 or step == args.steps:
            torch.save({"cfg": dict(vocab=V, d=128, layers=3, heads=2, ctx=args.seq),
                        "state": model.state_dict()}, OUT / f"ckpt_{gstep:04d}.pt")
            torch.save({"cfg": dict(vocab=V, d=128, layers=3, heads=2, ctx=args.seq),
                        "state": model.state_dict()}, OUT / "feng.pt")

    torch.save({"cfg": dict(vocab=V, d=128, layers=3, heads=2, ctx=args.seq),
                "state": model.state_dict()}, OUT / "feng.pt")
    print("done", time.time() - t0)


@torch.no_grad()
def generate_samples(model, itos, stoi, ctx, n=70, device="cpu"):
    prompts = ["《詩經·周南·關雎》\n關關雎鳩", "《詩經·秦風·蒹葭》\n蒹葭蒼蒼", "《楚辭·離騷》\n帝高陽之苗裔兮", "《詩經·小雅·鹿鳴》\n呦呦鹿鳴"]
    out = []
    for i, p in enumerate(prompts):
        ids = [stoi.get(c, UNK) for c in p]
        idx = torch.tensor([ids], dtype=torch.long)
        g = torch.Generator().manual_seed(100 + i)
        for _ in range(n):
            logits = model(idx)[:, -1, :] / 0.85
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1, generator=g)
            idx = torch.cat([idx, nxt], dim=1)[:, -ctx:]
        out.append("PROMPT: " + p.replace("\n", " ") + "\n" + "".join(itos[i] for i in idx[0].tolist()) + "\n")
    return "\n".join(out)


if __name__ == "__main__":
    main()