# -*- coding: utf-8 -*-
"""青铎 · 后续训练 第 2 步：规则判官（六维打分）→ 每组取规则前 5 名交教师复评。
用法: python3 rlhf/judge_rules.py [pool.jsonl] [topk=5]"""
import json, re, sys, random
from pathlib import Path
from collections import defaultdict
HERE = Path(__file__).resolve().parent

HINTS = {
 '愛情相思': "相思 思君 君心 我心 願君 與子 偕老 同袍 鸳鸯 雙飛 連理 結髮 歡愛 恩愛 執手 攜手 良人 夫君 妾 相思 相憶 相憐 合歡 同心 情 愛 戀 羅 淚 夢".split(),
 '閨怨美人': "閨 妾 蛾眉 容華 紅顏 佳人 美女 美人 淚 泣 怨 妒 恨 空房 獨宿 孤 枕 鏡 釵 裙 妝 羅 帷 芳 憐".split(),
 '離別': "別 離 送 執手 揮手 岐路 長亭 南浦 河梁 孤舟 孤帆 各一方 天一方 長相思 何時 見 行".split(),
 '思鄉行役': "故鄉 鄉 歸 家 客 行役 羈 旅 遊子 征夫 關山 道遠 萬里 千里 舟 車 馬 路 遠".split(),
 '征戍戰爭': "戰 兵 軍 戈 弓 劍 鼓 旗 旌 胡 虜 匈奴 單于 塞 邊 刀 血 死 功 甲 鎧 營 陣 馬 騎 城".split(),
 '飲酒': "酒 觴 杯 醉 酌 樽 壺 酣 飲 醒 醪".split(),
 '遊仙': "仙 神 靈 玉女 王母 崑崙 蓬萊 長生 不死 丹 藥 鶴 駕 龍 雲車 浮丘 洪崖 玉京 太清 羽".split(),
 '山水自然': "山 水 風 雲 雨 雪 霜 露 月 日 江 湖 海 川 泉 石 溪 峰 嶺 林 樹 花 草 鳥 魚 煙 霞 春 秋".split(),
 '詠物': "蟬 柳 竹 松 梅 桃 李 蓮 蓉 燕 雁 鶴 雀 蝶 蜂 鷹 桐 桂 菊 蘭 螢 燭 扇 鏡 琴 簟 席 屏 帷 衣 荷".split(),
 '悼亡傷逝': "死 亡 墓 墳 哭 哀 悼 殞 喪 逝 泉 冥 悲 泣 魂 挽 白楊 松柏 長夜 終".split(),
 '節令': "春 夏 秋 冬 元 上巳 七 九 重陽 寒食 冬至 除 歲 節 社 三月 七月 九月 朔 至".split(),
 '宴樂頌贊': "宴 饗 嘉會 筵 歌 舞 絲竹 琵琶 箏 笙 簫 笛 鐘鼓 瑟 壽 皇 天子 明君 社稷 宗廟 郊 祀 祭 福 祿 萬民 庶 元首 群臣 賓 主 樂".split(),
 '述懷言志': "志 懷 心 慨 嘆 吾 我 命 時 世 道 窮 達 身 名 獨 憂 思 感 嗟 生 老 悲 年 歲 白 顏 貧 病".split(),
}

def judge(it):
    genre, theme, text, eos = it['genre'], it['theme'], it['text'], it['eos']
    body = text.replace('<unk>', '')
    raw_cls = [c for c in re.split(r'[，。！？；]', body) if c.strip()]
    cl = [re.sub(r'[^一-鿿]', '', c) for c in raw_cls]
    cl = [c for c in cl if c]
    s = ''.join(cl); n = len(s)
    rec = dict(eos=bool(eos), n=n, nclause=len(cl), unk=text.count('<unk>'))
    if not cl:
        rec.update(style=0.0, hint=0.0, distinct=0.0, maxrun=0, clause_dup=1.0, frag=0.0, qmark=0, leak=0, chu_low=0, rule=-5.0)
        return rec
    if genre == '楚辭':
        style = sum(1 for c in cl if '兮' in c) / len(cl)
    elif genre == '詩經':
        style = sum(1 for c in cl if len(c) == 4) / len(cl)
    elif genre in ('樂府', '古詩'):
        style = sum(1 for c in cl if len(c) == 5) / len(cl)
    else:
        style = sum(1 for c in cl if 4 <= len(c) <= 9) / len(cl)
    hint = sum(1 for k in HINTS.get(theme, []) if k in s) / max(1, min(8, len(HINTS.get(theme, []))))
    g4 = [s[i:i + 4] for i in range(max(0, n - 3))]
    distinct = len(set(g4)) / max(1, len(g4))
    maxrun = max((len(x) for x in re.findall(r'(.)\1+', s)), default=1)
    clause_dup = 1 - len(set(cl)) / len(cl)
    frag = sum(1 for c in cl if len(c) <= 2) / len(cl)
    qmark = body.count('？') + body.count('?')
    leak = 1 if (genre in ('樂府', '古詩') and '兮' in body) else 0
    chu_low = 1 if (genre == '楚辭' and style < 0.5) else 0
    sc = 0.0
    sc += 1.0 if eos else 0.0
    sc += 1.0 if 36 <= n <= 140 else (0.5 if (24 <= n < 36 or n > 140) else 0.0)
    sc += 1.2 * style
    sc += 1.0 * min(1.0, hint * 1.5)
    sc += 1.0 * distinct
    sc -= 1.0 * clause_dup
    sc -= 0.8 if rec['unk'] else 0
    sc -= 0.5 if maxrun >= 4 else 0
    sc -= 0.8 * min(1.0, frag * 2.5)
    sc -= 1.0 * leak
    sc -= 0.6 * chu_low
    sc -= 0.3 if qmark >= 3 else 0
    rec.update(style=round(style, 3), hint=round(hint, 3), distinct=round(distinct, 3), maxrun=maxrun,
               clause_dup=round(clause_dup, 3), frag=round(frag, 3), qmark=qmark, leak=leak, chu_low=chu_low, rule=round(sc, 3))
    return rec

def gkey(it):
    return it['genre'] + '|' + it['theme'] + '|' + it['mode'] + '|' + it.get('head', '')

def main():
    pool = sys.argv[1] if len(sys.argv) > 1 else str(HERE / 'pool.jsonl')
    topk = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    items = [json.loads(l) for l in open(pool, encoding='utf-8')]
    for i, it in enumerate(items):
        it['idx'] = i; it.update(judge(it))
    with open(HERE / 'pool_scored.jsonl', 'w', encoding='utf-8') as f:
        for it in items: f.write(json.dumps(it, ensure_ascii=False) + '\n')
    groups = defaultdict(list)
    for it in items: groups[gkey(it)].append(it)
    tmap = {}; lines = []
    rnd = random.Random(7)
    for gi, (k, arr) in enumerate(sorted(groups.items())):
        arr.sort(key=lambda x: -x['rule'])
        picks = arr[:topk]
        rnd.shuffle(picks)
        g0 = arr[0]
        head = f"\n===== G{gi:02d} {g0['genre']}·{g0['theme']}" + (f" 起句：{g0.get('head','')}" if g0['mode'] == 'A2' else '') + f"（组内 {len(arr)} 篇，规则分 {arr[0]['rule']:.2f}~{arr[-1]['rule']:.2f}）====="
        lines.append(head)
        for ci, it in enumerate(picks):
            cid = f'G{gi:02d}-{ci}'
            tmap[cid] = it['idx']
            tail = '' if it['eos'] else '〔未完，断于字数上限〕'
            lines.append(f"[{cid}] {it['text']}{tail}")
    open(HERE / 'teacher_candidates.txt', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    json.dump(tmap, open(HERE / 'teacher_map.json', 'w'), ensure_ascii=False)
    # 统计
    import statistics
    sc = [it['rule'] for it in items]
    print('items', len(items), 'groups', len(groups), 'rule mean %.3f median %.3f' % (statistics.mean(sc), statistics.median(sc)))
    print('eos rate %.3f  leak rate %.3f  chu_low %.3f' % (sum(it['eos'] for it in items) / len(items),
          sum(it['leak'] for it in items) / len(items), sum(it['chu_low'] for it in items) / len(items)))

if __name__ == '__main__':
    main()
