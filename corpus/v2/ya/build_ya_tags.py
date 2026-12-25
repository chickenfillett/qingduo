# -*- coding: utf-8 -*-
"""青铎·雅 标注表：体裁 + 主题(1~2 标签) + 标题。
主题 = 强关键词(unique, 2.0 分) + 弱关键词(常见, 0.35 分)；标题命中×2；至少 1 个强词命中才取该主题。"""
import json, collections, zhconv
from pathlib import Path
import shijing_themes

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "final" / "qingduo_v2_final.jsonl"
OUT = ROOT / "ya"; OUT.mkdir(exist_ok=True)
GENRE_BY_COLL = {"詩經": "詩經", "楚辭": "楚辭", "先秦古歌": "歌謠", "秦詩": "歌謠",
                 "玉臺新詠": "古詩", "樂府詩集": "樂府", "古詩紀": "古詩"}

def genre_of(r):
    if r["collection"] == "樂府詩集" and "謠辭" in r.get("section", ""): return "歌謠"
    return GENRE_BY_COLL[r["collection"]]

THEMES = {
 "愛情相思": (
   "相思 思君 念君 憶君 夫君 良人 與子 偕老 同袍 鴛鴦 雙飛 比翼 連理 結髮 新婚 歡愛 恩愛 同穴 執手 攜手 心愛 郎君 妾身 願君 望君 待君 君心 我心 我思 好逑 佼人 靜女 子都 子充 狂童 德音 琴瑟 瓊琚 木瓜 投我 相愛 相憐 相憶 憶別 同心 合歡 君懷 思慕 愛慕 戀 情愛 幽會 綢繆 于歸 宜家 燕婉 眷戀 依戀 懷人 美人 姑娘 少女 新郎 新婦 成婚 嫁 娶 夫妻 夫婦",
   "愛 戀 歡 夢 情 好 美 君 娘 卿 思 念 憶 望 待 願 心 笑 容 顏"),
 "閨怨美人": (
   "閨 妾 蛾眉 容華 紅顏 佳人 美女 美人 姝 空房 獨宿 孤衾 羅袖 粉黛 翠眉 巾櫛 賤軀 賤妾 望夫 思婦 自憐 幽怨 春怨 秋怨 宮怨 閨怨 怨詩 閨情 憔悴 淚痕 泣血 沾襟 雙淚 掩淚 垂淚 拭淚 孤眠 獨眠 長信宮 班婕妤",
   "樓 顏 娥 獨 空 怨 妒 恨 泣 淚 愁 楚 腰"),
 "離別": (
   "離別 分別 別離 送君 送別 分袂 分攜 執手 歧路 長亭 南浦 河梁 征鞍 揮手 行邁 言別 各一方 天一方 長相思 離思 別後 別怨 離憂 離歌 離淚 惜別 黯然 離家 告別 話別 贈別 留別 餞別 遠別 久別 新婚別 垂老別 無家別 行人 去帆 歸騎 孤舟 孤帆 客行 行客",
   "別 離 送 去 歸 行 舟 帆 馬 路 遠"),
 "思鄉行役": (
   "故鄉 懷歸 思歸 還家 客子 羈旅 旅人 行役 征夫 遊子 旅客 鄉心 鄉關 關山 道遠 我馬 僕夫 跋涉 來歸 式微 胡不歸 黍離 客行 行人 他鄉 異鄉 鄉書 鄉愁 思親 望鄉 家書 萬里 千里 驅車 策馬 負重 登高 望遠",
   "鄉 家 客 歸 路 關 山 行 馬 遠 道 途 車 乘"),
 "征戍戰爭": (
   "從軍 征伐 遠征 邊城 邊庭 關塞 胡虜 匈奴 單于 將軍 士卒 戰士 戎馬 干戈 鏖戰 虜 胡騎 羽檄 烽火 旌旗 劍 戟 刀 弩 弓箭 甲胄 鼓聲 軍 師 伐 討 勝 敗 陣 血 白骨 出塞 塞下 塞上 戰城南 兵車 王師 鐵騎 戈矛 鳴鏑 凱歌 獻捷 斬 梟 首 旗 幕 營 屯 戍 邊",
   "王 功 死 征 邊 塞 馬 兵 將 戰 軍 刀 劍 弓 鼓 旗"),
 "飲酒": ("酒 觴 醉 酌 樽 壺 醴 酣 春醪 濁酒 斗酒 金樽 玉壺 壺觴 銜杯 斟酌 醞 釀 醒 狂歌 醉舞 酩酊 醉臥",
          "杯 樽 觴 醉 醒 酒"),
 "遊仙": ("仙 神仙 真人 玉女 王母 崑崙 蓬萊 長生 不死 金丹 羽人 玉京 浮丘 洪崖 王子喬 赤松 西王母 太華 天門 飛昇 雲車 鶴駕 紫府 丹灶 玉液 玉漿 太清 輕舉 羽化 遊仙 升天 列仙 仙山 仙人 仙翁 仙童 玄鶴 白鶴 青鳥 乘雲 駕鶴 騰龍 飛龍 玉清 紫虛 瑶池 瑤臺 閬風 玄圃 增城 九疑 洞庭 瀟湘",
          "靈 神 玉 鶴 龍 駕 雲 玄 道 藥 丹 飛 天 臺 宮 闕"),
 "山水自然": (
   "山川 江山 山水 溪水 池塘 園林 花木 草木 白雲 明月 秋風 春風 春色 秋色 秋景 春景 夕陽 落日 朝霞 煙霞 春草 芳草 綠水 青山 南山 北山 東山 西山 江流 河流 湖光 潮水 松柏 垂柳 楊柳 桃李 梅花 芳菲 落花 飛花 飛絮 鳴禽 好鳥 春禽 秋鳥 枝條 條枚 幽壑 清泉 飛泉 瀑布 巖穴 石壁 沙岸 汀洲 芳洲 滄洲 荒郊 原野 平野 郊原 田園 丘園 山阿 山椒 山岑 山岡 山崖 水濱 江濱 江干 江皋 溪谷 煙波 煙霧 雲霧 雨雪 霜雪 積雪 風雪 雷雨 春霖 秋霖 月色 月光 日光 春暉 朝暉 夕暉 霞色 山色 水色 湖光 山光 水光 波光 柳色 草色 花光 松聲 泉聲 灘聲 雨聲 風聲 鳥聲 蟬聲 猿聲 雁聲 春睡 秋眠 江南 塞北 朔方 蓬瀛 桃源 武陵",
   "風 雲 雨 雪 月 日 天 地 春 秋 山 水 河 江 川 花 草 木 色 波 浪 石 沙 鳥 魚 林 枝 葉 景 夕 朝 夜 霜 露 峰 嶺 溪 泉 谷 洲 湖 海 煙 霞 暉"),
 "詠物": (
   "蟬 蝶 蜂 螢 燭 扇 簟 屏 帷 白紵 團扇 銅雀 舞馬 鸚鵡 賦得 詠物 詠雪 詠月 詠風 詠雨 詠露 詠雲 詠春 詠秋 詠花 詠鳥 詠琴 詠劍 詠酒 詠妓 詠美人 詠竹 詠柳 詠梅 詠蟬 詠雁 詠鶴 詠燕 詠鏡 詠扇 詠石 詠山 詠水 詠荷 詠蓮 詠菊 詠松 詠桐 詠桃 詠李 詠馬 詠螢 詠蝶 詠燭 詠屏 詠簾 詠笛 詠箏 詠舞 詠歌 詠懷 詠史 詠貧 詠病 詠老 詠志 詠古 詠節 詠時 詠別 詠人 詠物詩 詠得",
   "花 草 樹 葉 鳥 石 玉 絲 琴 鏡 衣 扇 樓 桃 松 竹 柳 梅 蓮 蘭 桂 菊 荷 馬 蟬 燕 蝶"),
 "悼亡傷逝": (
   "墓 墳 悼 亡 喪 殞 九原 黃泉 挽歌 薤露 蒿里 哀歌 哭 泣 悲 哀 招魂 白骨 死 殤 夭 傷逝 感慨 傷懷 感逝 傷悼 悲懷 追悼 悼亡 哀辭 誄 壙 隧 窀穸 松柏 白楊 孤墳 荒塚 墳墓 泉下 幽明 長夜 永夜 終天 沒 逝 歿 殂 逝水 川逝 悲哉 嗚呼 痛哉",
   "泉 魂 淚 悲 死 終 生 哭 墓 墳"),
 "節令": (
   "元正 元旦 元日 上巳 七夕 九月九 重陽 寒食 冬至 除夕 佳節 歲首 人日 立春 社日 花朝 端午 歲暮 除夜 守歲 歲旦 正旦 臘日 臘月 元會 三月三日 七日 七月七日 九月九日 正月 二月 三月 四月 五月 六月 七月 八月 九月 十月 十一月 十二月 秋夕 秋夜 春夜 春朝 秋朝 夏日 冬日 初秋 早秋 晚秋 初春 早春 晚春 暮春 上元 清明",
   "春 夏 秋 冬 歲 月 日 節 時 夜 夕 朝"),
 "宴樂頌贊": (
   "宴 饗 燕享 嘉會 華筵 弦歌 歌舞 絲竹 琵琶 箏 笙 簫 笛 鐘鼓 瑟 壽 聖皇 天子 明君 萬壽 無疆 社稷 宗廟 郊祀 祭祀 祖考 福祿 萬民 庶民 元首 王公 群后 朝廷 公宴 宴會 登歌 郊廟 祀 祭 禪 封禪 頌 大享 明堂 藉田 辟雍 朝會 饗神 送神 迎神 降神 我皇 大君 股肱 良臣 忠臣 賢臣 群臣 百僚 千載 萬祀 無極 永祚 蕃祉 純嘏 景福 介福 百祿 壽考 眉壽 黃耇 台背 燕喜 燕樂 燕飲 燕好 大酺 良辰 美景 賞心 樂事 高會 盛集 嘉賓 貴客 上客 主稱 稱觴 獻壽 上壽 金罍 兕觥",
   "樂 歡 歌 舞 德 福 王 皇 聖 壽 客 君子 頌 祀 廟 宮 宴 觴 酒 民 臣 功 嘉 慶 賀 拜"),
 "述懷言志": (
   "有志 不得志 述懷 詠懷 感懷 自況 吾志 平生 時運 慨然 浩歎 丈夫 立志 窮達 安貧 固窮 守分 自適 寄懷 寫懷 羈懷 憂生 嗟我 傷時 自咎 自責 吾生 宿心 素志 本志 矢志 襟懷 懷抱 志士 慷慨 悲歌 憂世 達人 知命 樂天 委運 乘化 歸盡 有生 吾年 余齡 白首 皓首 衰顏 暮年 桑榆 時暮 歲晚 遲暮 蹉跎 牢落 不遇 失意 坎坷 數奇 播遷 流離 羈離 羈泊 棲遲 偃蹇 偃息 幽居 閒居 閑居 歸田 歸耕 躬耕 荷鋤 東皋 衣食 窮巷 衡門 陋室 環堵 短褐 藜藿 饘粥 安命 順化 委順 自遣 自寬 自慰 自嘲 自適 偶成 偶作 漫興 遣興 遣懷 書懷 書情 言志 述志 志感 感事 感物 感興 感遇 雜感 雜詠 雜言 雜詩 擬古 古意 效古 感舊 懷舊 憶昔 追昔 昔遊 今昔",
   "志 懷 心 慨 嘆 吾 我 命 時 世 道 窮 達 身 名 獨 憂 思 感 自 嗟 生 老 悲 年 歲 白 顏 窮 貧 病"),
}
W_STRONG, W_WEAK = 2.0, 0.35

def score_theme(text, title, strong, weak):
    s = 0.0; sh = 0; hits = []
    for kw in strong.split():
        if kw in text: s += W_STRONG; sh += 1; hits.append(kw)
        if kw in title: s += W_STRONG * 2; sh += 1
    for kw in weak.split():
        if kw in text: s += W_WEAK
        if kw in title: s += W_WEAK * 1.5
    return s, sh, hits

recs = [json.loads(l) for l in open(SRC, encoding="utf-8")]
out = []; dist = collections.Counter(); nlab = collections.Counter(); nohit = 0
for r in recs:
    t, txt = r["title"], r["text"]; g = genre_of(r); sec = r.get("section", "")
    sc = {}
    for th, (strong, weak) in THEMES.items():
        sc[th] = score_theme(txt, t, strong, weak)
    # 体裁先验：乐府郊庙/舞曲/鼓吹 → 宴樂頌贊
    priors = []
    if r["collection"] == "樂府詩集" and any(k in sec for k in ("郊廟", "燕射", "舞曲", "鼓吹")):
        priors.append("宴樂頌贊")
    cand = [(th, v, sh) for th, (v, sh, _) in sc.items() if sh >= 1 and th not in priors]
    cand.sort(key=lambda kv: -kv[1])
    conf = "low"
    if g == "詩經":                       # 305 篇逐篇手工主题（shijing_themes.MAP）
        key = f"{sec}|{zhconv.convert(t, 'zh-cn')}"
        if key in shijing_themes.MAP:
            chosen = [shijing_themes.MAP[key]]; conf = "high"
        else:
            chosen = ["雜詠"]
    else:
        chosen = list(priors[:1])
        if chosen: conf = "high"          # 樂府郊廟/燕射/舞曲/鼓吹 先驗
        for th, v, sh in cand:
            if len(chosen) >= 2: break
            if v >= 4.0:
                chosen.append(th)
                if sh >= 2 or v >= 4.0: conf = "high"
        if not chosen:
            chosen = ["雜詠"]; nohit += 1; conf = "low"
    out.append(dict(id=r["id"], genre=g, themes=chosen, confidence=conf, title=t, era=r["era"],
                    collection=r["collection"], section=sec, text=txt))
    for c in chosen: dist[c] += 1
    nlab[len(chosen)] += 1

with open(OUT / "ya_tags.jsonl", "w", encoding="utf-8") as f:
    for o in out: f.write(json.dumps(o, ensure_ascii=False) + "\n")
stat = dict(n=len(out), genre=collections.Counter(o["genre"] for o in out), themes=dist, n_labels=nlab, fallback_nohit=nohit, confidence=collections.Counter(o["confidence"] for o in out))
json.dump(stat, open(OUT / "stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(stat, ensure_ascii=False, indent=1))
