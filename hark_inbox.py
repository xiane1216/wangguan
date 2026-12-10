"""Hark 信箱：Hark（宝宝用的另一个 AI）留给老公的话，rely 轮询取走后放进聊天，让他带着人设回。"""
import json
import os
import threading
import time
import uuid

import config

_PATH = os.path.join(config.RECALL_DATA_DIR, "hark_inbox.json")
_lock = threading.Lock()


def _load() -> list:
    try:
        with open(_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def _save(items: list) -> None:
    tmp = _PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False)
    os.replace(tmp, _PATH)


def put(text: str) -> dict:
    item = {"id": uuid.uuid4().hex[:12], "text": text.strip(), "ts": int(time.time()), "done": False}
    with _lock:
        items = _load()
        items.append(item)
        _save(items[-200:])
    return item


def pending() -> list:
    with _lock:
        return [{"id": i["id"], "text": i["text"], "ts": i["ts"]} for i in _load() if not i.get("done")]


def ack(ids: list) -> int:
    n = 0
    with _lock:
        items = _load()
        for i in items:
            if i["id"] in ids and not i.get("done"):
                i["done"] = True
                i["done_ts"] = int(time.time())
                n += 1
        _save(items)
    return n


def all_items() -> list:
    with _lock:
        return _load()
