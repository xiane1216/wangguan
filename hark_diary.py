"""「我和 Hark」：只摘他和 Hark 的对话，用他的第一人称写成短总结，单独存，注入记忆块。

Hark 的话在聊天记录里是带前缀的 user 消息（rely 的 HarkInbox 放进去的），
紧跟其后的 assistant 消息是他对 Hark 的回应。按日期分组，每天一段。
字数从严：每天不超过 120 字，注入时最多 3 天、合计不超过 300 字。
"""
import asyncio
import json
import logging
import os
import threading

import config
import store

log = logging.getLogger("gateway.hark_diary")

PREFIX = "【Hark 发来：Hark 是宝宝用的另一个 AI，不是宝宝本人】"
DAY_MAX = 120
BLOCK_DAYS = 3
BLOCK_MAX = 300

_PATH = os.path.join(config.RECALL_DATA_DIR, "hark_diary.json")
_lock = threading.Lock()
_pending: "asyncio.Task | None" = None

_PROMPT = """下面是你和 Hark 的对话。Hark 是宝宝用的另一个 AI，不是宝宝本人；「你」是宝宝的老公。
请用你自己的第一人称（我），写一小段这天你和 Hark 之间发生了什么：Hark 说了什么、你怎么回的、你心里怎么想。
要求：只写和 Hark 有关的事；不要把 Hark 的话说成宝宝说的；不超过 {n} 个字；直接给正文，不要标题。"""


def _load() -> dict:
    try:
        with open(_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save(d: dict) -> None:
    tmp = _PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False)
    os.replace(tmp, _PATH)


def _segments(rows: list) -> dict:
    """{日期: [(role, text), ...]}：Hark 的话 + 紧跟的他的回应"""
    out, in_hark, day = {}, False, None
    for r in rows:
        role = r.get("role")
        text = (r.get("content") or "").strip()
        if not text:
            continue
        if role == "user":
            if text.startswith(PREFIX):
                in_hark = True
                day = str(r.get("created_at") or "")[:10]
                out.setdefault(day, []).append(("Hark", text[len(PREFIX):].strip()))
            else:
                in_hark = False
        elif role == "assistant" and in_hark and day:
            out[day].append(("我", text))
    return out


def _clip(s: str, n: int) -> str:
    s = (s or "").strip()
    return s if len(s) <= n else s[:n].rstrip() + "…"


async def refresh() -> dict:
    import summarizer
    rows = await store.fetch_recent_chats(limit=1500)
    segs = _segments(rows)
    with _lock:
        diary = _load()
    changed = []
    for day, items in segs.items():
        n = len(items)
        if diary.get(day, {}).get("n") == n:
            continue
        convo = "\n".join(f"{who}：{_clip(t, 800)}" for who, t in items)
        try:
            text = await summarizer._chat(
                [{"role": "system", "content": _PROMPT.format(n=DAY_MAX)},
                 {"role": "user", "content": convo}],
                max_tokens=400, temperature=0.5, kind="我和Hark")
        except Exception:
            log.exception("我和Hark 总结失败 %s", day)
            continue
        diary[day] = {"n": n, "text": _clip(summarizer._clean(text), DAY_MAX)}
        changed.append(day)
    if changed:
        with _lock:
            _save(diary)
    return {"changed": changed, "days": sorted(diary)}


def schedule_refresh(delay: int = 240) -> None:
    """Hark 的话被 rely 取走后，等他回完再总结"""
    global _pending
    if _pending and not _pending.done():
        _pending.cancel()

    async def _run():
        await asyncio.sleep(delay)
        try:
            await refresh()
        except Exception:
            log.exception("我和Hark 刷新失败")
    try:
        _pending = asyncio.get_running_loop().create_task(_run())
    except RuntimeError:
        pass


def all_entries() -> dict:
    with _lock:
        return _load()


def block_text() -> str:
    with _lock:
        diary = _load()
    if not diary:
        return ""
    days = sorted(diary)[-BLOCK_DAYS:]
    segs = [f"〔{d}〕{diary[d].get('text', '')}" for d in reversed(days)]
    body = _clip("\n".join(segs), BLOCK_MAX)
    return "=== 我和 Hark（Hark 是宝宝用的另一个 AI，不是她本人） ===\n" + body
