# -*- coding: utf-8 -*-
"""把「规则判官 + 教师盲评」汇总成两类训练数据：
  raft_sft.jsonl   教师/规则都认可的最优稿（混回 SFT 继续训）
  dpo_pairs.jsonl  同题「好稿 vs 差稿」偏好对（DPO 用）"""
import json, sys
from pathlib import Path
from collections import defaultdict
HERE = Path(__file__).resolve().parent

pool = [json.loads(l) for l in open(HERE / 'pool_scored.jsonl', encoding='utf-8')]
tmap = json.load(open(HERE / 'teacher_map.json'))
tsc = json.load(open(HERE / 'teacher_scores.json'))

groups = defaultdict(list)
for cid, idx in tmap.items():
    g = cid.split('-')[0]
    it = dict(pool[idx]); it['cid'] = cid; it['ts'] = tsc[cid]; it['tt'] = sum(tsc[cid])
    groups[g].append(it)

raft = []; pairs = []; seen = set()
for g, arr in sorted(groups.items()):
    arr.sort(key=lambda x: (-x['tt'], -x['rule']))
    top = arr[0]
    rag = pool[top['idx']]
    if top['tt'] >= 4:   # 整组都差的（教师总分 <4）不入 RAFT，免得学坏
        raft.append(dict(mode='RAFT', prompt=rag['prompt'], target=rag['text'], id='rft_%d' % top['idx'],
                         genre=rag['genre'], theme=rag['theme'], tt=top['tt'], rule=top['rule']))
    if len(arr) > 1 and arr[1]['tt'] >= 4 and arr[1]['tt'] >= top['tt'] - 1 and top['tt'] >= 4:
        it = arr[1]; rag = pool[it['idx']]
        raft.append(dict(mode='RAFT', prompt=rag['prompt'], target=rag['text'], id='rft_%d' % it['idx'],
                         genre=rag['genre'], theme=rag['theme'], tt=it['tt'], rule=it['rule']))
    def add(c, r):
        if c['idx'] == r['idx']: return
        dt = c['tt'] - r['tt']; dr = round(c['rule'] - r['rule'], 3)
        if dt >= 2 or (dt >= 1 and dr >= 0.8):
            k = (c['idx'], r['idx'])
            if k in seen: return
            seen.add(k)
            pc = pool[c['idx']]; pr = pool[r['idx']]
            pairs.append(dict(prompt=pc['prompt'], chosen=pc['text'], rejected=pr['text'],
                              genre=pc['genre'], theme=pc['theme'], mode=pc['mode'],
                              t_c=c['tt'], t_r=r['tt'], rule_c=pc['rule'], rule_r=pr['rule']))
    add(arr[0], arr[-1])
    if len(arr) >= 4: add(arr[0], arr[-2])
    if len(arr) >= 5: add(arr[1], arr[-1])
    if len(arr) >= 5: add(arr[1], arr[-2])

with open(HERE / 'raft_sft.jsonl', 'w', encoding='utf-8') as f:
    for it in raft: f.write(json.dumps(it, ensure_ascii=False) + '\n')
with open(HERE / 'dpo_pairs.jsonl', 'w', encoding='utf-8') as f:
    for it in pairs: f.write(json.dumps(it, ensure_ascii=False) + '\n')
print('raft items', len(raft), 'dpo pairs', len(pairs))
print('raft by genre', {g: sum(1 for r in raft if r['genre'] == g) for g in sorted(set(r['genre'] for r in raft))})
print('pairs by genre', {g: sum(1 for r in pairs if r['genre'] == g) for g in sorted(set(r['genre'] for r in pairs))})
lengths = [len(r['target']) for r in raft]
print('raft target len mean %.1f min %d max %d' % (sum(lengths) / len(lengths), min(lengths), max(lengths)))
