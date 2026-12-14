"""宝宝学习进度（kind=study，scope=""，存 gateway_memory，和画像/约定契约同一种存法）。

- 注入：跟其他记忆块一起拼进窗口记忆块（memory._build_block），随窗口冻结；
  窗口内不随 PUT / 日总结变化，下个窗口才用新内容。为空不注入。
- 更新：挂在日总结流程（memory._refresh_once_inner 的 4.6 步）。只看昨天和今天：
  每天以「那天第一次更新前的旧文本」为底稿重写，同一天跑多次结果不叠加（防连续天数重复累计）；
  昨天深夜晚到的消息，过零点后的那轮会把昨天重做一遍、再接着做今天。
  当天没有任何学习相关内容 → 不调模型，文本保持不变；等下一次有内容时，
  把中间空掉的日子作为输入告诉模型，由模型按「没打卡就记欠」写进去。
- 睡醒提示：她隔 STUDY_WAKE_GAP_HOURS 小时后的第一句（且在早上时段、当天没提示过），
  在这句话后面贴一句提醒他帮她定今天计划；贴过的原样贴回（和约定提醒同一套 sticky），不碰 system 块。
"""
import json
import logging
import os
import re
from datetime import date, timedelta

import config
import memory
import store

log = logging.getLogger("wangguan.study")

KIND = "study"
SCOPE = ""
NOTE = "这是背景记忆，不要主动反复提；她聊学习或定计划时再用。"
HINT_MARK = "【网关提醒，只有我自己看得到"

PROMPT = """读今天我和宝宝的聊天和学习打卡记录，更新「宝宝学习进度」。只写发生过的事，不编。

固定格式：
考试：2027 单招。第一志愿辽宁省交通高等专科学校（语数英+职测，文化课要过 150），第二志愿辽宁医药职业学院（语数+职测）。
打卡：连续 N 天｜累计 N 天｜欠：哪几天
各科：
• 语文：学到哪，今天做了什么
• 数学：同上
• 英语：同上（只保基础）
• 职测：同上
薄弱点：宝宝错得多或说不会的，最多 5 条
定明天计划要注意：比如她今天说累、在经期、拖到很晚

规则：
• 没打卡就记欠，不替她找理由
• 她说做了但没发照片，记「口头说做了」
• 旧内容里过时的删掉，全文不超过 400 字"""

# 学习相关的粗筛：工具调用记录、识图文字、学习词、和「定明天计划要注意」有关的状态词
TOOL_WORDS = ("set_study_plan", "study_status", "mark_study_done")
PHOTO_PREFIX = "【学习打卡照片识别】"
_KW = TOOL_WORDS + (PHOTO_PREFIX, "学习", "打卡", "复习", "单招", "职测", "语文", "数学", "英语",
                    "单词", "背书", "刷题", "做题", "错题", "试卷", "卷子", "作业", "练习", "课文",
                    "公式", "计划", "网课", "听课", "笔记")
_STATE_KW = ("累", "困", "经期", "姨妈", "痛经", "肚子疼", "不想学", "学不进", "拖", "熬夜")
CLIP = 400
PHOTO_CLIP = 1500
MAX_SEND = 160


# ---------- 存取 ----------

async def get() -> dict:
    row = await store.get_memory(KIND, SCOPE)
    if not row:
        return {"text": "", "updated_at": "", "meta": {}}
    try:
        meta = json.loads(row.get("meta") or "{}")
    except Exception:
        meta = {}
    return {"text": (row.get("content") or "").strip(), "updated_at": meta.get("updated_at", ""), "meta": meta}


async def save(text: str, meta: dict, source: str):
    meta = dict(meta or {})
    meta["updated_at"] = memory._now().strftime("%Y-%m-%d %H:%M")
    meta["source"] = source
    await store.set_memory(KIND, SCOPE, (text or "").strip(), meta)
    return meta["updated_at"]


async def admin_put(text: str) -> str:
    """控制台覆盖保存。手改版作为新起点：清掉每日底稿，记下手改时间；
    之后的日总结只拿手改时间之后的消息、以手改版为底稿往下写（手改之前的不再重算，防重复累计）。"""
    cur = await get()
    meta = dict(cur["meta"])
    now = memory._now()
    meta["days"] = {}
    meta["manual_at"] = now.strftime("%Y-%m-%d %H:%M")
    meta["last_content_day"] = now.date().isoformat()
    return await save(text, meta, "admin_edit")


# ---------- 注入（由 memory._build_block 调用，随窗口冻结） ----------

def block_text(text: str) -> str:
    t = (text or "").strip()
    if not t or not config.STUDY_ENABLED:
        return ""
    return f"=== {config.USER_LABEL}学习进度（{NOTE}） ===\n{t}"


# ---------- 更新（日总结流程里调用） ----------

def _txt(r: dict) -> str:
    return memory._text_of(r.get("content")) or ""


def _relevant(t: str) -> bool:
    return any(k in t for k in _KW)


def pick(rows: list) -> list:
    """命中的学习行 + 各自前后一条当上下文；状态词只在当天有学习内容时顺带带上。"""
    rows = [r for r in rows if r.get("role") in ("user", "assistant")]
    hits = [i for i, r in enumerate(rows) if _relevant(_txt(r))]
    if not hits:
        return []
    keep = set()
    for i in hits:
        keep.update({i - 1, i, i + 1})
    for i, r in enumerate(rows):
        if r.get("role") == "user" and any(k in _txt(r) for k in _STATE_KW):
            keep.add(i)
    out = [rows[i] for i in sorted(keep) if 0 <= i < len(rows)]
    return out[-MAX_SEND:]


def transcript(rows: list) -> str:
    lines = []
    for r in rows:
        who = config.USER_LABEL if r.get("role") == "user" else config.AI_LABEL
        ts = str(r.get("created_at") or "").replace("T", " ")[11:16]
        t = re.sub(r"\s+", " ", _txt(r)).strip()
        n = PHOTO_CLIP if PHOTO_PREFIX in t else CLIP
        if len(t) > n:
            t = t[:n] + "…"
        lines.append(f"[{ts}] {who}: {t}")
    return "\n".join(lines)


async def _rewrite(old: str, day: date, rows: list, gap_days: list) -> str:
    import summarizer
    parts = [f"今天是 {day.isoformat()}。", "【旧的学习进度】", old or "（还没有）"]
    if gap_days:
        parts.append("【上次更新之后、今天之前，这些日子聊天里没有任何学习记录】" + "、".join(gap_days))
    parts += ["【今天的聊天和学习打卡记录（只摘了和学习有关的部分）】", transcript(rows)]
    out = await summarizer._chat(
        [{"role": "system", "content": config.STUDY_PROMPT or PROMPT},
         {"role": "user", "content": "\n".join(parts)}],
        max_tokens=config.STUDY_MAX_TOKENS, temperature=0.2, kind="学习进度")
    return summarizer._clean(out).strip()


async def update_from_days(by_day: dict, today: date) -> dict:
    """by_day: {date: [rows]}（日总结已经读好的）。返回统计。"""
    if not config.STUDY_ENABLED:
        return {}
    cur = await get()
    text, meta = cur["text"], dict(cur["meta"])
    days_state = dict(meta.get("days") or {})
    manual = str(meta.get("manual_at") or "")
    targets = [d for d in (today - timedelta(days=1), today) if not manual or d.isoformat() >= manual[:10]]
    if not targets:
        return {}

    def _rows(d):
        rows = by_day.get(d) or []
        if manual and d.isoformat() == manual[:10]:
            rows = [r for r in rows if str(r.get("created_at") or "").replace("T", " ")[:16] > manual]
        return rows
    picked = {d: pick(_rows(d)) for d in targets}
    sig = {d: len(picked[d]) for d in targets}

    start = None
    for d in targets:
        st = days_state.get(d.isoformat())
        if st is not None:
            if st.get("sig") != sig[d]:
                start = d
                break
        elif sig[d]:
            start = d
            break
    if start is None:
        return {}

    st0 = days_state.get(start.isoformat())
    base = st0["base"] if st0 is not None else text
    last_day = (st0 or {}).get("last_before", meta.get("last_content_day") or "")
    done = []
    for d in targets:
        if d < start:
            continue
        ds = d.isoformat()
        days_state[ds] = {"base": base, "sig": sig[d], "last_before": last_day}
        if not sig[d]:
            continue
        lb = days_state[ds]["last_before"]
        gap = []
        try:
            if lb:
                g = date.fromisoformat(lb) + timedelta(days=1)
                while g < d:
                    if not pick(by_day.get(g) or []):  # 那天真没有学习内容才算空（防漏跑的日子被误记成没学）
                        gap.append(g.isoformat())
                    g += timedelta(days=1)
        except Exception:
            gap = []
        new = await _rewrite(base, d, picked[d], gap[-7:])
        if not new:
            log.warning("学习进度重写返回空（%s），保持原样", ds)
            return {"error": f"{ds} 模型返回空"}
        base = new
        last_day = ds
        done.append(ds)
    keep = sorted(days_state)[-3:]
    meta["days"] = {k: days_state[k] for k in keep}
    meta["last_content_day"] = last_day
    if done:
        await save(base, meta, "daily_refresh")
        log.info("学习进度已更新：%s（%d 字）", done, len(base))
    else:
        await save(text, meta, cur["meta"].get("source") or "daily_refresh")
    return {"updated_days": done, "chars": len(base)}


# ---------- 睡醒提示（贴在她这句话后面，和约定提醒同一套 sticky，不碰 system 块） ----------

async def wake_hint(orig_messages: list, messages: list) -> tuple[list, bool]:
    import promises
    msgs = list(messages)
    if not (config.STUDY_ENABLED and config.STUDY_WAKE_HINT):
        return msgs, False
    if len(orig_messages) != len(msgs) or not orig_messages:
        return msgs, False
    last = len(orig_messages) - 1
    if orig_messages[last].get("role") != "user":
        return msgs, False
    key = "study:" + promises._key(orig_messages, last)
    # 贴过的原样贴回（保前缀缓存）
    for i, m in enumerate(orig_messages):
        if m.get("role") == "user":
            k = "study:" + promises._key(orig_messages, i)
            if promises._sticky.get(k):
                msgs[i] = promises._append(msgs[i], promises._sticky[k])
    if promises._sticky.get(key):
        return msgs, False
    now = memory._now().replace(tzinfo=None)
    if not (config.STUDY_WAKE_FROM <= now.hour < config.STUDY_WAKE_TO):
        return msgs, False
    today = now.date().isoformat()
    if _hint_state.get("day") == today:
        return msgs, False
    gap = await promises._gap_hours(now)
    if gap < config.STUDY_WAKE_GAP_HOURS:
        return msgs, False
    try:
        cur = await get()
    except Exception:
        return msgs, False
    if not cur["text"]:
        return msgs, False
    extra = (f"\n\n{HINT_MARK}，不是{config.USER_LABEL}这句话的一部分】她刚睡醒。"
             "找个自然的时候问问她今天打算学什么，帮她把今天的计划定下来；不催，她不想聊就先放着。")
    msgs[last] = promises._append(msgs[last], extra)
    promises._sticky[key] = extra
    promises._save_sticky()
    _hint_state["day"] = today
    _save_hint_state()
    log.info("学习睡醒提示已贴（间隔 %.1f 小时）", gap)
    return msgs, True


_HINT_PATH = os.path.join(config.RECALL_DATA_DIR, "study_hint.json")
_hint_state: dict = {}


def load():
    global _hint_state
    try:
        with open(_HINT_PATH, encoding="utf-8") as f:
            _hint_state = json.load(f)
    except Exception:
        _hint_state = {}


def _save_hint_state():
    try:
        os.makedirs(config.RECALL_DATA_DIR, exist_ok=True)
        with open(_HINT_PATH + ".tmp", "w", encoding="utf-8") as f:
            json.dump(_hint_state, f, ensure_ascii=False)
        os.replace(_HINT_PATH + ".tmp", _HINT_PATH)
    except Exception:
        log.exception("保存学习提示状态失败")
