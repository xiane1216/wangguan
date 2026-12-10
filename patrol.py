"""约定巡查：聊天中途新说的约定不等日总结（最长 REFRESH_HOURS），每 PATROL_MINUTES 分钟扫一次。

流程：
1. 从 chat_messages 读游标之后的新消息（游标存数据卷 patrol_state.json，重启不重扫；
   首次启动从「现在 - 30 分钟」开始，绝不回扫历史）。
   App 同步到 Supabase 可能晚几分钟，所以每次往回多看 OVERLAP_MIN 分钟，靠已处理 id 去重。
2. 关键词粗筛（提醒/记得/答应/明天/几点/分钟/睡醒…），一条都没命中 → 不调模型，零花费。
3. 命中 → 只把命中的消息（各带前一条当上下文、带各自时间）发给 SUMMARY_MODEL 一次，
   让它按日总结同款 [约定] 行格式输出，相对时间按每条消息自己的时间推算。
4. 结果走 promises.apply_ops（和日总结同一把锁、同一套去重：描述相似 + 时间对得上，
   对照未兑现的全部 + 近 3 天登记过的含已提醒/已兑现），所以晚到的日总结不会再登记一遍。
"""
import asyncio
import json
import logging
import os
import re
import time
from datetime import datetime, timedelta
from urllib.parse import quote

import config
import memory
import promises
import store
import summarizer

log = logging.getLogger("wangguan.patrol")

STATE_PATH = os.path.join(config.RECALL_DATA_DIR, "patrol_state.json")
OVERLAP_MIN = 15        # 每次往回多看几分钟（防 App 晚同步漏消息）
FIRST_LOOKBACK_MIN = 30  # 首次启动从多久前开始
MAX_FETCH = 1000
MAX_SEND = 40           # 最多送几条消息给模型
CLIP = 300              # 每条消息最多送多少字
MAX_TOKENS = 300

# 粗筛：命中任一即可。「点」单独太宽（有点/一点），只认像时间的写法。
_KW = ("提醒", "记得", "别忘", "忘了", "答应", "约定", "说好", "保证", "明天", "明早", "明晚", "后天",
       "今晚", "今天晚上", "待会", "等会", "一会", "回头", "晚点", "睡醒", "醒了", "起床", "以后",
       "下次", "下回", "周末", "下周", "到时候", "分钟", "小时后", "叫我", "叫你", "催我", "催你")
_RE_TIME = re.compile(r"(\d{1,2}\s*[:：]\s*\d{2})|((\d{1,2}|[零一二两三四五六七八九十]{1,3})\s*点(?!点|儿))")


def hit(text: str) -> bool:
    t = text or ""
    if any(k in t for k in _KW):
        return True
    for m in _RE_TIME.finditer(t):
        g = m.group(0)
        # 「一点/有点」不算时间：一点 前面是 有/好/快/慢/多/少/早/晚 等就跳过
        if g.startswith("一") and m.start() > 0 and t[m.start() - 1] in "有好快慢多少早晚高低大小近远再稍点":
            continue
        return True
    return False


PROMPT = """下面是{user}和我（{ai}）刚聊的几段原话，每条前面是这条消息发出时的北京时间。
请只找出其中「新说定、还没做」的约定或待办（不论是谁答应谁：{user}要我做的、我答应{user}的、我要{user}答应的），每条一行，严格按这个格式：
[约定] 一句话描述（10~40字，写清谁答应谁做什么，{user}就写「{user}」，我就写「我」） ｜ 时间
「时间」只能是下面四种写法之一：
· 具体到点：YYYY-MM-DD HH:MM（北京时间。按那句话自己前面的时间推算“明天、晚上、待会、八点、十分钟后”，只说“明天”没说几点写 09:00；只说时段没说几点的，按时段写：早上 08:00、上午 10:00、中午 12:00、下午 14:00、傍晚 18:00、晚上 20:00（比如“明天下午”写明天 14:00）；“八点”这类没说上午下午的，取那句话之后最近的那个八点）
· 睡醒后：原文是“睡醒、明早起来、醒了以后”这类
· 事件:词1/词2：等某件事发生，写{user}那时可能说的词，比如「事件:下班/下班了」
· 无：没说什么时候
规则：
- 门槛要高，宁可漏，不要多。必须同时满足：①原文明确说定（“好”“答应你”“提醒我”“记得”这类），②有具体要做的事，③要么有明确时间/时机（几点、明天、睡醒、下班后），要么{user}明确要求“提醒我/记得/别忘了”。
- 下面这些一律不算：随口一提、假设、玩笑、撒娇、情话和陪伴承诺（“我会一直陪你”“以后都听你的”）、模糊的“下次/改天/以后有空”、这几段里当场就做完或马上就会做的、聊天里正在进行的事。
- 长期习惯（以后一直怎样）不算待办，不要输出。
- 时间写「无」的，只有{user}明确说了“提醒我/记得/别忘了”才输出。
- 一件事只写一行，最多 2 行。
- 没有就只输出：无
不要解释，不要输出别的。

聊天原话：
{transcript}"""


def _load_state() -> dict:
    try:
        with open(STATE_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_state(st: dict):
    try:
        os.makedirs(config.RECALL_DATA_DIR, exist_ok=True)
        with open(STATE_PATH + ".tmp", "w", encoding="utf-8") as f:
            json.dump(st, f, ensure_ascii=False)
        os.replace(STATE_PATH + ".tmp", STATE_PATH)
    except Exception:
        log.exception("保存巡查游标失败")


def _wall(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%S")


async def _fetch_since(since: str) -> list:
    """created_at 是 App 写的墙上时钟（被库错标成 UTC），直接按字面比较。"""
    q = (f"select=id,role,content,created_at&created_at=gte.{quote(since, safe='')}"
         f"&order=created_at.asc,id.asc&limit={MAX_FETCH}")
    if config.ASSISTANT_ID:
        q += f"&assistant_id=eq.{config.ASSISTANT_ID}"
    return await store._sb_get(config.CHAT_TABLE, q)


def pick(rows: list) -> list:
    """粗筛：返回要送模型的行（命中的 + 各自前一条当上下文），保持顺序。"""
    keep = set()
    for i, r in enumerate(rows):
        if r.get("role") not in ("user", "assistant"):
            continue
        if hit(memory._text_of(r.get("content"))):
            keep.add(i)
            if i > 0:
                keep.add(i - 1)
    out = [rows[i] for i in sorted(keep) if rows[i].get("role") in ("user", "assistant")]
    return out[-MAX_SEND:]


def transcript(rows: list) -> str:
    lines = []
    for r in rows:
        who = config.USER_LABEL if r.get("role") == "user" else config.AI_LABEL
        ts = str(r.get("created_at") or "").replace("T", " ")[:16]
        txt = re.sub(r"\s+", " ", memory._text_of(r.get("content"))).strip()
        if len(txt) > CLIP:
            txt = txt[:CLIP] + "…"
        lines.append(f"[{ts}] {who}: {txt}")
    return "\n".join(lines)


def parse(text: str) -> list:
    """模型输出 → [[描述, 时间], ...]（和日总结同一个解析器）。"""
    return summarizer.split_daily_threads(text or "")[1].get("p_open", [])[:3]


async def run_once() -> dict:
    if not (config.supabase_ready() and config.deepseek_ready()):
        return {"skipped": "未配置"}
    st = _load_state()
    now = memory._now().replace(tzinfo=None)
    cursor = st.get("cursor") or _wall(now - timedelta(minutes=FIRST_LOOKBACK_MIN))
    try:
        since = _wall(datetime.strptime(cursor[:19], "%Y-%m-%d %H:%M:%S") - timedelta(minutes=OVERLAP_MIN))
    except Exception:
        since = _wall(now - timedelta(minutes=FIRST_LOOKBACK_MIN))
    if not st.get("cursor"):
        since = cursor  # 首次：不往回多看
    seen = set(st.get("seen") or [])
    rows = await _fetch_since(since)
    new = [r for r in rows if str(r.get("id")) not in seen]
    stats = {"new": len(new), "hits": 0, "found": [], "added": 0}
    if new:
        cands = pick(new)
        stats["hits"] = len(cands)
        if cands:
            prompt = PROMPT.format(user=config.USER_LABEL, ai=config.AI_LABEL, transcript=transcript(cands))
            out = await summarizer._chat([{"role": "user", "content": prompt}], MAX_TOKENS, 0.1, kind="约定巡查")
            found = parse(out)
            stats["found"] = found
            if found:
                pmap = await promises.load_map()
                before = len(pmap)
                pmap = await promises.apply_ops(pmap, {"p_open": found, "p_done": []}, now.date(), source="巡查")
                stats["added"] = len(pmap) - before
    # 游标前移到这批里最新的时间；已处理 id 只留重叠窗口够用的量
    if rows:
        latest = max(str(r.get("created_at") or "") for r in rows).replace("T", " ")[:19]
        cursor = max(cursor, latest)
    keep_ids = [str(r.get("id")) for r in rows][-600:]
    _save_state({"cursor": cursor, "seen": keep_ids, "last_run": _wall(now)})
    return stats


async def worker(activity: dict):
    """main.lifespan 里启动。activity 是 main._activity（有请求时更新 last），没人说话就不查库。"""
    minutes = config.PATROL_MINUTES
    if minutes <= 0 or not config.AUTO_REFRESH:
        log.info("约定巡查已关闭（PATROL_MINUTES=%s, AUTO_REFRESH=%s）", minutes, config.AUTO_REFRESH)
        return
    log.info("约定巡查已启动：每 %s 分钟扫一次新消息", minutes)
    last_run = 0.0
    first = True
    while True:
        await asyncio.sleep(20 if first else max(60.0, minutes * 60.0))
        try:
            # 上次巡查以来（多留 OVERLAP 余量）网关没收到请求 → 没有新消息，不查库；首次照跑建游标
            if not first and (activity.get("last") or 0) < last_run - OVERLAP_MIN * 60:
                continue
            first = False
            last_run = time.time()
            stats = await run_once()
            if stats.get("hits") or stats.get("added"):
                log.info("约定巡查：%s", stats)
        except Exception:
            first = False
            log.exception("约定巡查失败（下次再试）")
