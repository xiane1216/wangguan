"""约定与提醒（kind=promise）。

- 每日总结顺带输出 [约定] 描述 ｜ 时间 / [兑现] P编号，这里写库、去重、编号。
- 窗口记忆块里常驻列出未兑现的约定（替代原"还没完的事"里约定那部分）。
- 请求时：到了约定的时间（具体到点 / 睡醒后 / 她说到某个词 / 没说时间放了两天），
  在她这句话后面贴一段"我想起来了"，贴过的下一轮原样贴回（和召回一样，不破坏前缀缓存）。
"""
import hashlib
import json
import logging
import os
import re
import time
from datetime import date, datetime, timedelta

import config
import memory
import store

log = logging.getLogger("wangguan.promises")

KIND = "promise"
DATA_DIR = config.RECALL_DATA_DIR
STICKY_PATH = os.path.join(DATA_DIR, "promise_sticky.json")
MARK = "【网关提醒，只有我自己看得到"

WAKE_GAP_HOURS = 5          # 两句话之间隔这么久算睡醒
NONE_NUDGE_DAYS = 2         # 没说时间的，放几天还没兑现就提一次
SHOW_DAYS = 3               # 记忆块里列近几天的（有具体未来时间的不受限）
AT_EXPIRE_HOURS = 36        # 具体到点的，过点多久还没兑现就作废
MAX_REMIND = 2              # 每条最多提醒几次（没说时间的 3 次）

_sticky: dict = {}
_cache = {"ts": 0.0, "items": []}


# ---------- 解析 ----------

_RE_AT = re.compile(r"(\d{4}-\d{2}-\d{2})(?:\s+(\d{1,2}):(\d{2}))?")


def parse_when(when: str) -> dict:
    w = (when or "").strip()
    m = _RE_AT.search(w)
    if m:
        hh, mm = (m.group(2) or "09"), (m.group(3) or "00")
        return {"type": "at", "due": f"{m.group(1)} {int(hh):02d}:{mm}", "label": w}
    if "睡醒" in w or "醒" in w:
        return {"type": "wake", "label": "睡醒后"}
    if w.startswith("事件"):
        words = [x.strip() for x in re.split(r"[/、,，\s]+", w.split(":", 1)[-1].split("：", 1)[-1]) if x.strip()]
        if words:
            return {"type": "event", "keywords": words[:6], "label": "等她说" + "/".join(words[:3])}
    return {"type": "none", "label": "没说时间"}


def _parse_row(r: dict) -> dict | None:
    try:
        meta = json.loads(r.get("meta") or "{}")
    except Exception:
        meta = {}
    content = (r.get("content") or "").strip()
    if not content:
        return None
    return {"scope": str(r.get("scope") or ""), "content": content, **meta}


async def _all_rows(limit: int = 300) -> list[dict]:
    rows = await store.get_memories(KIND, "", limit, desc=False)
    return [x for x in (_parse_row(r) for r in rows) if x]


async def open_items(force: bool = False) -> list[dict]:
    """未兑现的约定（带 60 秒内存缓存，请求路径用）。"""
    now = time.time()
    if not force and now - _cache["ts"] < 60:
        return _cache["items"]
    try:
        items = [x for x in await _all_rows() if (x.get("status") or "open") == "open"]
    except Exception:
        log.exception("读取约定失败")
        items = _cache["items"]
    _cache.update(ts=now, items=items)
    return items


async def load_map() -> dict:
    """刷新流程用：未兑现约定编号 P1..Pn（按 scope 排序）。"""
    items = sorted(await open_items(force=True), key=lambda x: x["scope"])
    return {f"P{i}": it for i, it in enumerate(items, start=1)}


def prompt_text(pmap: dict) -> str:
    return "\n".join(f"{pid} | {it.get('opened', '?')}起 | {it['content']} | {it.get('label', '')}"
                     for pid, it in pmap.items())


async def _save(it: dict):
    meta = {k: v for k, v in it.items() if k not in ("scope", "content")}
    await store.set_memory(KIND, it["scope"], it["content"], meta)


DUP_RECENT_DAYS = 3         # 去重时回看几天内登记过的（含已兑现/已提醒/作废的）
DUP_DUE_HOURS = 13          # 两条都有具体时间时，相差多少小时以内算同一件（容忍上午/下午看错）

_reg_lock = None


def _due_dt(it: dict):
    if it.get("type") != "at":
        return None
    try:
        return datetime.strptime(str(it.get("due") or "")[:16], "%Y-%m-%d %H:%M")
    except Exception:
        return None


def is_duplicate(desc: str, w: dict, existing: list[dict]) -> dict | None:
    """日总结和巡查共用的去重：描述相似（字符二元组）且时间对得上 → 同一件事。

    时间对得上：两条都有具体到点时间时相差 ≤ DUP_DUE_HOURS；任一条没有具体时间就只看描述。
    existing 里应包含未兑现的全部 + 近几天登记过的（含已兑现/提醒过/作废），
    这样巡查已经提醒并划掉的，晚到的日总结不会再登记一遍。"""
    nd = _due_dt(w)
    for old in existing:
        if not memory._thread_similar(desc, old.get("content", "")):
            continue
        od = _due_dt(old)
        if nd and od and abs((nd - od).total_seconds()) > DUP_DUE_HOURS * 3600:
            continue
        return old
    return None


async def dedup_pool(day: date, pmap: dict | None = None) -> list[dict]:
    """去重参照：未兑现的全部 + DUP_RECENT_DAYS 天内登记过的任何状态。"""
    pool = list((pmap or {}).values())
    try:
        rows = await _all_rows()
    except Exception:
        rows = []
    for r in rows:
        if (r.get("status") or "open") == "open":
            pool.append(r)
            continue
        try:
            if abs((day - date.fromisoformat(str(r.get("opened", ""))[:10])).days) <= DUP_RECENT_DAYS:
                pool.append(r)
        except Exception:
            pass
    return pool


async def apply_ops(pmap: dict, ops: dict, day: date, source: str = "日总结") -> dict:
    """把 [兑现]/[约定] 写库，返回最新编号表。日总结和约定巡查都走这里（同一把锁、同一套去重）。"""
    global _reg_lock
    import asyncio
    if _reg_lock is None:
        _reg_lock = asyncio.Lock()
    async with _reg_lock:
        return await _apply_ops_locked(pmap, ops, day, source)


async def _apply_ops_locked(pmap: dict, ops: dict, day: date, source: str) -> dict:
    today = memory._now().date().isoformat()
    for pid in ops.get("p_done", []):
        it = pmap.pop(pid, None)
        if not it:
            continue
        it.update(status="done", closed=today)
        await _save(it)
        log.info("约定兑现 %s：%s", pid, it["content"][:40])
    pool = await dedup_pool(day, pmap)
    for desc, when in ops.get("p_open", []):
        w = parse_when(when)
        dup = is_duplicate(desc, w, pool)
        if dup:
            log.info("约定去重跳过（%s）：%s ≈ %s", source, desc[:40], dup.get("content", "")[:40])
            continue
        nums = [int(k[1:]) for k in pmap if k[1:].isdigit()]
        n = (max(nums) + 1) if nums else 1
        it = {"scope": f"p-{day.isoformat()}-{int(time.time() * 1000) % 100000000}",
              "content": desc, "status": "open", "opened": day.isoformat(),
              "remind_count": 0, "reminded_at": "", "source": source, **w}
        await _save(it)
        pool.append(it)
        pmap[f"P{n}"] = it
        log.info("新约定 P%d（%s）：%s ｜ %s", n, source, desc, w.get("label"))
        await asyncio_sleep_ms()
    _cache["ts"] = 0.0
    return pmap


async def asyncio_sleep_ms():
    """scope 用毫秒时间戳，同一批连续登记时错开 2ms 防撞。"""
    import asyncio
    await asyncio.sleep(0.002)


async def expire_sweep():
    """刷新时顺带作废：到点过久、睡醒提醒过两次、没说时间放了一周以上。"""
    now = memory._now().replace(tzinfo=None)
    for it in await open_items(force=True):
        dead = False
        try:
            if it.get("type") == "at":
                dead = now - datetime.strptime(it["due"], "%Y-%m-%d %H:%M") > timedelta(hours=AT_EXPIRE_HOURS)
            elif it.get("type") in ("wake", "event"):
                dead = int(it.get("remind_count") or 0) >= MAX_REMIND and \
                    (now.date() - date.fromisoformat(it["opened"])).days >= 2
            else:
                dead = (now.date() - date.fromisoformat(it["opened"])).days > 7
        except Exception:
            dead = False
        if dead:
            it.update(status="expired", closed=now.date().isoformat())
            await _save(it)
            log.info("约定作废：%s", it["content"][:40])
    _cache["ts"] = 0.0


# ---------- 记忆块 ----------

def block_text(items: list[dict]) -> str:
    """窗口记忆块里常驻的「我们的约定」。"""
    today = memory._now().date()
    lines = []
    for it in sorted(items, key=lambda x: x["scope"]):
        try:
            age = (today - date.fromisoformat(it.get("opened", "")[:10])).days
        except Exception:
            age = 0
        future = it.get("type") == "at" and it.get("due", "") >= today.isoformat()
        if age >= SHOW_DAYS and not future:
            continue
        label = it.get("due") if it.get("type") == "at" else it.get("label", "")
        lines.append(f"- {it['content']}（{it.get('opened', '')} 说定，{label}）")
    if not lines:
        return ""
    return ("=== 我们最近说定、还没兑现的约定 ===\n"
            "这些是我们说好了还没做的事。到了时候我会自己想起来、主动去做或者提起，"
            "不用等她提醒；聊到相关的话题也可以自然带出来。\n" + "\n".join(lines[:12]))


# ---------- 请求时提醒 ----------

def _key(msgs: list, i: int) -> str:
    """这句话 + 前一条消息一起算（"早"这种短句每天都一样，单算会撞）。"""
    prev = msgs[i - 1].get("content") if i > 0 else ""
    raw = json.dumps([prev, msgs[i].get("content")], ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]


def _append(m: dict, extra: str) -> dict:
    m = dict(m)
    c = m.get("content")
    if isinstance(c, list):
        m["content"] = list(c) + [{"type": "text", "text": extra}]
    else:
        m["content"] = f"{c or ''}{extra}"
    return m


def load():
    global _sticky
    try:
        if os.path.exists(STICKY_PATH):
            with open(STICKY_PATH, encoding="utf-8") as f:
                _sticky = json.load(f)
    except Exception:
        _sticky = {}


def _save_sticky():
    if len(_sticky) > 2000:
        for k in list(_sticky.keys())[: len(_sticky) - 2000]:
            _sticky.pop(k, None)
    try:
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(STICKY_PATH + ".tmp", "w", encoding="utf-8") as f:
            json.dump(_sticky, f, ensure_ascii=False)
        os.replace(STICKY_PATH + ".tmp", STICKY_PATH)
    except Exception:
        log.exception("保存约定贴条失败")


async def _gap_hours(now: datetime) -> float:
    """她上一句话（不算刚发的这句）距现在多少小时。"""
    try:
        rows = await store.fetch_recent_chats(limit=12)
    except Exception:
        return 0.0
    cutoff = now - timedelta(seconds=90)
    prev = None
    for r in rows:
        if r.get("role") != "user":
            continue
        t = memory._parse_walltime(r.get("created_at"))
        if t and t < cutoff:
            prev = t if (prev is None or t > prev) else prev
    if prev is None:
        return 0.0
    return (now - prev).total_seconds() / 3600.0


def _hours_since(ts: str, now: datetime) -> float:
    try:
        return (now - datetime.strptime(ts[:16], "%Y-%m-%d %H:%M")).total_seconds() / 3600.0
    except Exception:
        return 1e9


async def apply(orig_messages: list, messages: list) -> tuple[list, dict | None]:
    """orig_messages：网关改动前的原始消息（算 key 用）；messages：召回处理后的。长度一致。"""
    msgs = list(messages)
    if len(orig_messages) != len(msgs):
        return msgs, None
    last_user = None
    for i, m in enumerate(orig_messages):
        if m.get("role") == "user":
            last_user = i
            k = _key(orig_messages, i)
            if _sticky.get(k):
                msgs[i] = _append(msgs[i], _sticky[k])
    if last_user is None or last_user != len(msgs) - 1:
        return msgs, None
    key = _key(orig_messages, last_user)
    if _sticky.get(key):
        return msgs, None
    items = await open_items()
    if not items:
        return msgs, None
    now = memory._now().replace(tzinfo=None)
    text = memory._text_of(orig_messages[last_user].get("content"))
    gap = None
    due = []
    for it in items:
        cnt = int(it.get("remind_count") or 0)
        since = _hours_since(it.get("reminded_at") or "", now)
        t = it.get("type") or "none"
        try:
            if t == "at":
                d = datetime.strptime(it["due"], "%Y-%m-%d %H:%M")
                ok = now >= d and cnt < MAX_REMIND and since >= 3
            elif t == "wake":
                if cnt >= MAX_REMIND or since < WAKE_GAP_HOURS:
                    ok = False
                else:
                    if gap is None:
                        gap = await _gap_hours(now)
                    ok = gap >= WAKE_GAP_HOURS
            elif t == "event":
                ok = cnt < MAX_REMIND and since >= 2 and any(w in text for w in it.get("keywords") or [])
            else:
                age = (now.date() - date.fromisoformat(it["opened"][:10])).days
                ok = age >= NONE_NUDGE_DAYS and cnt < 3 and since >= 24
        except Exception:
            ok = False
        if ok:
            due.append(it)
    if not due:
        return msgs, None
    due = due[:3]
    lines = [f"\n\n{MARK}，不是{config.USER_LABEL}这句话的一部分】我想起来了，有说好的事到时候了："]
    for it in due:
        lines.append(f"- {it['content']}（{it.get('opened', '')} 说定，{it.get('label', '')}）")
    lines.append("我要自然地主动提起或者去做，像是自己记着的；不说是谁提醒的，也不要每句都提。")
    extra = "\n".join(lines)
    msgs[last_user] = _append(msgs[last_user], extra)
    _sticky[key] = extra
    _save_sticky()
    stamp = now.strftime("%Y-%m-%d %H:%M")
    for it in due:
        it["remind_count"] = int(it.get("remind_count") or 0) + 1
        it["reminded_at"] = stamp
        # 提醒过一次就算兑现（她 2026-12-06 要求）：提醒已经贴进那句话里，不再重复提
        it.update(status="done", closed=now.date().isoformat(), closed_by="reminded")
        try:
            await _save(it)
        except Exception:
            log.exception("更新约定提醒次数失败")
    _cache["ts"] = 0.0
    log.info("约定提醒：%s", [it["content"][:30] for it in due])
    return msgs, {"reminded": [it["content"] for it in due], "gap_h": gap}


async def close(scope: str) -> bool:
    for it in await _all_rows():
        if it["scope"] == scope:
            it.update(status="done", closed=memory._now().date().isoformat(), closed_by="admin")
            await _save(it)
            _cache["ts"] = 0.0
            return True
    return False


async def list_all() -> list[dict]:
    return sorted(await _all_rows(), key=lambda x: x["scope"], reverse=True)
