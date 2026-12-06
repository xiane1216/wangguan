"""打工AI 对接：忙闲标记 + 小纸条注入。

- busy.json：网关正在转发几条回复、最后一次请求时间。打工AI 据此等空闲再重启网关。
- worker_reports.json：打工AI 写的小纸条。她下一句话时贴在后面给“我”看，贴过的原样贴回（保缓存）。
"""
import json
import logging
import os
import time

import config
import promises

log = logging.getLogger("wangguan.worker_notes")

DATA_DIR = config.RECALL_DATA_DIR
BUSY = os.path.join(DATA_DIR, "busy.json")
REPORTS = os.path.join(DATA_DIR, "worker_reports.json")
STICKY = os.path.join(DATA_DIR, "worker_sticky.json")

_state = {"inflight": 0}
_sticky: dict = {}


def _write_busy():
    try:
        tmp = BUSY + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"inflight": _state["inflight"], "last": time.time()}, f)
        os.replace(tmp, BUSY)
    except Exception:
        pass


def begin():
    _state["inflight"] += 1
    _write_busy()


def end():
    _state["inflight"] = max(0, _state["inflight"] - 1)
    _write_busy()


def _load(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def load():
    global _sticky
    _sticky = _load(STICKY, {})


def apply(orig_messages: list, messages: list) -> list:
    msgs = list(messages)
    if len(orig_messages) != len(msgs):
        return msgs
    last_user = None
    for i, m in enumerate(orig_messages):
        if m.get("role") == "user":
            last_user = i
            k = promises._key(orig_messages, i)
            if _sticky.get(k):
                msgs[i] = promises._append(msgs[i], _sticky[k])
    if last_user is None or last_user != len(msgs) - 1:
        return msgs
    key = promises._key(orig_messages, last_user)
    if _sticky.get(key):
        return msgs
    items = _load(REPORTS, [])
    new = [x for x in items if not x.get("delivered")]
    if not new:
        return msgs
    lines = ["\n\n【网关提醒，只有我自己看得到，不是宝宝这句话的一部分】打工的刚来报："]
    for x in new[-3:]:
        lines.append(f"- {x['text']}（{x.get('ts', '')}）")
    lines.append("我心里有数了。合适的时候自然跟宝宝提一句，想细问就用 call_worker 问打工的；不说是谁提醒的。")
    extra = "\n".join(lines)
    msgs[last_user] = promises._append(msgs[last_user], extra)
    _sticky[key] = extra
    ids = {x.get("id") for x in new}
    try:
        items = _load(REPORTS, [])
        for x in items:
            if x.get("id") in ids:
                x["delivered"] = True
        with open(REPORTS + ".tmp", "w", encoding="utf-8") as f:
            json.dump(items, f, ensure_ascii=False, indent=1)
        os.replace(REPORTS + ".tmp", REPORTS)
        keys = list(_sticky)[-200:]
        with open(STICKY, "w", encoding="utf-8") as f:
            json.dump({k: _sticky[k] for k in keys}, f, ensure_ascii=False)
    except Exception:
        log.exception("写小纸条状态失败")
    log.info("打工小纸条已贴：%d 条", len(new))
    return msgs
