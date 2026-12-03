"""每条请求花了多少钱：按 DeepSeek 官方价格表实时记账。

价格（元 / 百万 tokens，2026-12 官方价格页）：
                  缓存命中   缓存未命中   输出
  deepseek-v4-pro  0.30      9.0         27.0   （高峰）
  deepseek-flash   0.04      2.0         8.0    （高峰）
空闲时段 = 高峰价的一半。
高峰：北京时间周一至周五（不含中国法定节假日）9:00-12:00、14:00-18:00；
其余时段（含周末、法定节假日全天）为空闲。
法定节假日从 holiday-cn（国务院公布的放假安排）自动拉取并缓存到数据卷。

记录存在 RECALL_DATA_DIR/cost_log.jsonl，一行一条；/admin/cost 查看。
"""
import json
import logging
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx

import config

log = logging.getLogger("cost")
TZ = ZoneInfo("Asia/Shanghai")
DATA_DIR = config.RECALL_DATA_DIR
LOG_PATH = os.path.join(DATA_DIR, "cost_log.jsonl")

# 高峰价：(缓存命中, 缓存未命中, 输出) 元/百万 tokens
PEAK_PRICES = {
    "deepseek-v4-pro": (0.30, 9.0, 27.0),
    "deepseek-flash": (0.04, 2.0, 8.0),
    "deepseek-v4-flash": (0.04, 2.0, 8.0),   # 旧名，按 Flash 计费
    "deepseek-v4-flash-vision-exp": (0.04, 2.0, 8.0),
}

_holidays: dict = {}   # year -> set("YYYY-MM-DD")


def _price(model: str) -> tuple:
    m = str(model or "").strip().lower()
    if m in PEAK_PRICES:
        return PEAK_PRICES[m]
    if "flash" in m:
        return PEAK_PRICES["deepseek-flash"]
    return PEAK_PRICES["deepseek-v4-pro"]


def _hol_path(year: int) -> str:
    return os.path.join(DATA_DIR, f"holidays_{year}.json")


async def ensure_holidays(year: int) -> bool:
    """拉取并缓存某年法定节假日（放假的日子）。成功返回 True。"""
    if year in _holidays:
        return True
    p = _hol_path(year)
    data = None
    if os.path.exists(p):
        try:
            with open(p, encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            data = None
    if data is None:
        urls = [f"https://cdn.jsdelivr.net/gh/NateScarlet/holiday-cn@master/{year}.json",
                f"https://raw.githubusercontent.com/NateScarlet/holiday-cn/master/{year}.json"]
        async with httpx.AsyncClient(timeout=15) as c:
            for u in urls:
                try:
                    r = await c.get(u)
                    if r.status_code == 200:
                        data = r.json()
                        break
                except Exception:
                    continue
        if data is None or not data.get("days"):
            return False
        try:
            os.makedirs(DATA_DIR, exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
        except Exception:
            pass
    _holidays[year] = {d["date"] for d in data.get("days", []) if d.get("isOffDay")}
    return True


def period(now: datetime | None = None) -> tuple[str, str]:
    """返回 (时段 'peak'/'idle', 原因)。"""
    now = (now or datetime.now(TZ)).astimezone(TZ)
    day = now.strftime("%Y-%m-%d")
    if now.weekday() >= 5:
        return "idle", "周末"
    hol = _holidays.get(now.year)
    if hol is not None and day in hol:
        return "idle", "法定节假日"
    h = now.hour + now.minute / 60.0
    if 9 <= h < 12 or 14 <= h < 18:
        return "peak", "工作日高峰" + ("" if hol is not None else "（节假日表未取到，按工作日算）")
    return "idle", "工作日闲时"


def compute(model: str, usage: dict, when: datetime | None = None) -> dict:
    usage = usage or {}
    hit = int(usage.get("prompt_cache_hit_tokens") or 0)
    miss = usage.get("prompt_cache_miss_tokens")
    prompt = int(usage.get("prompt_tokens") or 0)
    miss = int(miss) if miss is not None else max(0, prompt - hit)
    out = int(usage.get("completion_tokens") or 0)
    reasoning = int(((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
    per, why = period(when)
    ph, pm, po = _price(model)
    k = 1.0 if per == "peak" else 0.5
    c_hit, c_miss, c_out = hit * ph * k / 1e6, miss * pm * k / 1e6, out * po * k / 1e6
    total_in = hit + miss
    return {
        "hit": hit, "miss": miss, "out": out, "reasoning": reasoning,
        "hit_rate": round(hit / total_in, 4) if total_in else None,
        "period": per, "why": why,
        "yuan_hit": round(c_hit, 6), "yuan_miss": round(c_miss, 6), "yuan_out": round(c_out, 6),
        "yuan": round(c_hit + c_miss + c_out, 6),
    }


def record(model: str, usage: dict, kind: str = "聊天", started: datetime | None = None) -> dict | None:
    if not usage:
        return None
    try:
        when = (started or datetime.now(TZ)).astimezone(TZ)
        rec = {"ts": when.strftime("%Y-%m-%d %H:%M:%S"), "kind": kind, "model": model,
               **compute(model, usage, when)}
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec
    except Exception:
        log.exception("记账失败")
        return None


def usage_from_sse(buf: bytes) -> dict | None:
    """从整段 SSE 字节里找最后一个带 usage 的 chunk。"""
    last = None
    for line in buf.split(b"\n"):
        if b'"usage"' not in line or not line.startswith(b"data:"):
            continue
        try:
            obj = json.loads(line[5:].strip())
        except Exception:
            continue
        u = obj.get("usage")
        if u:
            last = u
    return last


def read(days: int = 7, limit: int = 100) -> dict:
    rows = []
    if os.path.exists(LOG_PATH):
        with open(LOG_PATH, encoding="utf-8") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    today = datetime.now(TZ).date()
    by_day: dict = {}
    for r in rows:
        d = r["ts"][:10]
        try:
            if (today - datetime.strptime(d, "%Y-%m-%d").date()).days >= days:
                continue
        except Exception:
            continue
        x = by_day.setdefault(d, {"n": 0, "yuan": 0.0, "peak_yuan": 0.0, "idle_yuan": 0.0,
                                  "hit": 0, "miss": 0, "out": 0, "by_kind": {}})
        x["n"] += 1
        x["yuan"] += r["yuan"]
        x["peak_yuan" if r["period"] == "peak" else "idle_yuan"] += r["yuan"]
        x["hit"] += r["hit"]
        x["miss"] += r["miss"]
        x["out"] += r["out"]
        x["by_kind"][r["kind"]] = round(x["by_kind"].get(r["kind"], 0.0) + r["yuan"], 4)
    for x in by_day.values():
        tot = x["hit"] + x["miss"]
        x["hit_rate"] = round(x["hit"] / tot, 4) if tot else None
        for k in ("yuan", "peak_yuan", "idle_yuan"):
            x[k] = round(x[k], 4)
    return {"now_period": period()[0], "now_why": period()[1],
            "days": dict(sorted(by_day.items(), reverse=True)),
            "recent": list(reversed(rows[-limit:]))}
