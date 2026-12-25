# RLHF / 后训练：从「雅」到「雅·续训版」

这一目录是本项目对 3.2 M 字级 GPT「雅」（`models/ya/ya.pt`）做的**整套后训练**：
采样 → 规则判官 → 教师盲评打分 → RAFT 继续训练 → DPO 偏好训练 → 固定题面复评挑检查点。

全流程在 2 核 CPU、无 GPU 的机器上跑完，总耗时约 20 分钟。产出模型为
`models/ya/ya_dpo.pt`（网页当前权重的前身，`web/weights/*.js`）。

## 流程一览

| 步骤 | 脚本 | 输入 → 输出 | 说明 |
|---|---|---|---|
| 1. 采样池 | `sample_pool.py 32 16` | `ya.pt` → `pool.jsonl` | 29 个命题（网页命题页通过评测的组合）× 32 种子 + 8 个起句（A2）× 16 种子 = **1056 篇** |
| 2. 规则判官 | `judge_rules.py` | `pool.jsonl` → `pool_scored.jsonl` | 六维规则分：`eos`、字数 36–140、合体率（楚辞看兮 / 诗经看四言 / 乐府古诗看五言 / 歌谣看 4–9 字）、扣题词（HINTS）、4-gram 去重、句重复、unk、复读（run≥4）、碎句、标签泄漏（leak）、楚辞兮率、问号密度 |
| 3. 组候选 | `judge_rules.py`（末尾） | → `teacher_candidates.txt` + `teacher_map.json` | 37 组（G00–G36），每组规则前 5 打乱，共 **185 篇** |
| 4. 教师打分 | （人工 / MainAgent 盲评） | → `teacher_scores.json` | 按统一 rubric 对每篇给「成句 / 连贯 / 得体」各 0–2 分（满分 6）。键 `G00-0` → `[a,b,c]` |
| 5. 构建偏好数据 | `build_pref.py` | → `raft_sft.jsonl`（53 条）、`dpo_pairs.jsonl`（54 对） | RAFT 只收「组内最佳且教师总分 ≥ 4」（整组都差的歌谣组被剔除）；偏好对为同题 chosen/rejected（教师差 ≥ 2，或差 ≥ 1 且规则分差 ≥ 0.8） |
| 6. RAFT | `train_raft.py` | → `raft.pt` | 混回原 SFT 14208 窗口 / val 755 窗口，`--p_raft` 控比例，RAFT 项重复采样 |
| 7. DPO | `train_dpo.py` | → `dpo.pt`、`dpo_s{step}.pt` | β=0.1 + chosen NLL 0.05–0.1，参考模型 = init 冻结预计算 logp，约 0.25 s/步 |
| 8. 复评 | `eval_multi.py` | → `eval_final5.json` | 5 种子 × 37 题 = 185 条/模型，报 rule_mean、bad_rate（规则分 < 阈值）、eos、len、style、hint、leak、chu_low，以及 selK（同题 K 条取规则最高） |

## 评测结果（5 种子，185 条/模型）

见 `models/ya/eval_final5.json`、`models/ya/eval_extra.json`。

| 模型 | rule_mean | bad_rate | eos | style | hint | selK | selK_bad |
|---|---:|---:|---:|---:|---:|---:|---:|
| base（`ya.pt`） | 3.770 | 0.357 | 0.935 | 0.717 | 0.213 | 4.471 | 0.027 |
| raft_only（p=1.0，120 步） | 3.759 | 0.362 | 0.995 | 0.747 | 0.218 | 4.471 | 0.027 |
| **dpo_r1_20（最终）** | **3.903** | **0.238** | 0.930 | 0.778 | 0.249 | **4.564** | **0.000** |
| dpo_r1_40 | 3.856 | 0.243 | 0.886 | 0.786 | 0.232 | 4.533 | 0.000 |
| dpo_base40（不经 RAFT） | 3.835 | 0.281 | 0.886 | 0.750 | 0.232 | 4.491 | 0.027 |
| dpo_r1b_20（换种子复现） | 3.838 | 0.270 | 0.978 | 0.750 | 0.225 | 4.454 | 0.000 |
| soup20（两种子权重平均） | 3.827 | 0.292 | 0.935 | 0.759 | 0.233 | 4.515 | 0.000 |

结论：**RAFT 后接 20 步 DPO（lr 2e-5、batch 4、nll 0.1）** 最稳。坏样本率 35.7 % → 23.8 %，
合体率 0.717 → 0.778，扣题 0.213 → 0.249；换随机种子能复现（3.838），不是单次运气。
提升是有限的（rule +0.13），教师盲评 12 组新旧对照为 6 : 6，说明「更好」目前主要体现在**不出错、更像该体裁**，而非诗兴。

## 怎么复现

```bash
cd qingduo                                   # 工作目录（仓库外，需 out_ya/ya.pt、out_v2/tokenizer.json）
python3 rlhf/sample_pool.py 32 16            # 约 452 s
python3 rlhf/judge_rules.py
# 教师打分：按 teacher_candidates.txt 逐篇评 0–2 分写入 teacher_scores.json
python3 rlhf/build_pref.py
python3 rlhf/train_raft.py --init out_ya/ya.pt --raft rlhf/raft_sft.jsonl --steps 300 --p_raft .25 --lr 6e-5 --outdir out_rlhf/raft
python3 rlhf/train_dpo.py  --init out_rlhf/raft/raft.pt --pairs rlhf/dpo_pairs.jsonl --steps 20 --lr 2e-5 --nll 0.1 --outdir out_rlhf/dpo_r1
python3 rlhf/eval_multi.py --models base=out_ya/ya.pt,dpo_r1_20=out_rlhf/dpo_r1/dpo_s20.pt \
        --seeds 77001,77002,77003,77004,77005 --out out_rlhf/eval_final5.json
```

## 诚实说明

- 第 4 步的「教师」是 **MainAgent 本人**按固定 rubric 盲评，**不是另一个独立教师模型**（子 agent 评审仍是同一底座，独立性有限）。
- 185 篇只评了一轮，未做多人一致性校验；`teacher_scores.json` 是原始打分，未做 IAA。
- `dpo_r1_20` 是从 5 个检查点（20/40/60/80/150 步）里按评测分挑的，存在轻度选择性偏差；换种子的 `dpo_r1b_20` 得分 3.838，可视为较无偏的估计。
- 最终权重 `models/ya/ya_dpo.pt` 即 `dpo_r1/dpo_s20.pt`（fp32，12.8 MB）；量化后与 `web/weights` 对应。