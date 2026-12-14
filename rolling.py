"""窗口内滚动压缩。

App 每次请求都会带上完整对话历史，网关若原样转发，上下文越滚越长，
DeepSeek 思考链一长就超时断流（报 stream was reset: PROTOCOL_ERROR）。

这里在转发前做一次压缩：
- user/assistant 消息超过 ROLLING_TRIGGER 条时，把最老的一批压成一段摘要；
- 只保留最近 ROLLING_KEEP 条原文；
- 摘要按窗口缓存，只对新出现的部分增量总结，不重复烧 token；
- 总结失败（上游抖动等）则退化为纯截断，绝不阻塞转发；
- 有工具调用也照常压：工具链整组处理，切点只落在宝宝的消息上，不会拆断；
- 只在最后一条是宝宝的新消息时才推进切点；他正在调工具的那一串沿用上次切点，
  保证同一轮里前后请求一致、思考链原样回传；
- 批量压：超过 ROLLING_TRIGGER 条才压一次，一次压到约 ROLLING_KEEP 条，
  之间只在末尾追加，前缀不变，缓存命中；
- 摘要超过 ROLLING_SUMMARY_MAX 字时，在压缩那一轮顺便把摘要本身再压一遍；
- 切点和摘要存盘（data/rolling_state.json），网关重启不重压。
"""
import hashlib
import json
import logging
import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import config
import summarizer

log = logging.getLogger(__name__)

# window_key -> {"summary": str, "cut": int, "fp": str, "ts": float}
_rolling: dict = {}
_STATE_PATH = os.path.join(getattr(config, "RECALL_DATA_DIR", "") or "/app/data", "rolling_state.json")
_state_loaded = False
_MAX_CACHE = 100
_TALK_ROLES = ("user", "assistant")

# ---- 消息时间戳（治"摘要没有时间观念"） ----
# App 传来的 messages 不带时间。网关在每条宝宝消息第一次出现时记下当时的时间，
# 存到 data/rolling_seen.json（重启不丢）。键 = 上一条内容 + 本条内容 的指纹，
# 避免"嗯""好"这类重复短句串时间。部署前就有的老消息记为空（不知道时间就不写）。
_SEEN_PATH = os.path.join(getattr(config, "RECALL_DATA_DIR", "") or "/app/data", "rolling_seen.json")
_SEEN_MAX = 5000
_seen = None


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return str(content or "")


def _seen_load() -> dict:
    global _seen
    if _seen is None:
        try:
            with open(_SEEN_PATH, encoding="utf-8") as f:
                _seen = json.load(f)
            if not isinstance(_seen, dict):
                _seen = {}
        except Exception:
            _seen = {}
    return _seen


def _seen_save():
    try:
        while len(_seen) > _SEEN_MAX:
            _seen.pop(next(iter(_seen)))
        tmp = _SEEN_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(_seen, f, ensure_ascii=False)
        os.replace(tmp, _SEEN_PATH)
    except Exception:
        log.exception("保存消息时间戳失败（不影响转发）")


def _mark_seen(talk) -> dict:
    """记录宝宝消息首次出现的时间，返回 {talk下标: "MM-DD HH:MM"}。失败返回空字典。"""
    try:
        seen = _seen_load()
        last_user = max((i for i, m in enumerate(talk) if m.get("role") == "user"), default=-1)
        now = datetime.now(ZoneInfo(config.TIMEZONE)).strftime("%m-%d %H:%M")
        stamps, changed, prev = {}, False, ""
        for i, m in enumerate(talk):
            cur = _text(m.get("content")).strip()
            if m.get("role") == "user":
                k = hashlib.sha256((prev + "\x00" + cur).encode("utf-8")).hexdigest()[:20]
                v = seen.get(k)
                if v is None:
                    v = now if i == last_user else ""
                    seen[k] = v
                    changed = True
                if v:
                    stamps[i] = v
            prev = cur
        if changed:
            _seen_save()
        return stamps
    except Exception:
        log.exception("记录消息时间戳失败（不影响转发）")
        return {}



def _key(system_text: str, first_user: str) -> str:
    """滚动摘要缓存键：只用第一条用户消息（对话锚点），不掺 system 文本。
    聊天和心跳共用一份摘要，心跳直接复用，不重补、不 miss。"""
    return hashlib.sha256((first_user or "").encode("utf-8")).hexdigest()[:16]


def _state_load():
    global _state_loaded
    if _state_loaded:
        return
    _state_loaded = True
    try:
        with open(_STATE_PATH, encoding="utf-8") as f:
            d = json.load(f)
        if isinstance(d, dict):
            _rolling.update(d)
    except Exception:
        pass


def _state_save():
    try:
        while len(_rolling) > _MAX_CACHE:
            oldest = min(_rolling, key=lambda k: _rolling[k].get("ts", 0))
            _rolling.pop(oldest)
        tmp = _STATE_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(_rolling, f, ensure_ascii=False)
        os.replace(tmp, _STATE_PATH)
    except Exception:
        log.exception("保存滚动摘要状态失败（不影响转发）")


def _fp(talk, cut: int) -> str:
    """切点前那段历史的指纹：她删消息/改历史时指纹变，摘要作废重来。
    只取每条前 200 字，网关贴在消息末尾的召回/小纸条不影响。"""
    h = hashlib.sha256()
    for m in talk[:cut]:
        h.update(str(m.get("role")).encode())
        h.update(_text(m.get("content"))[:200].encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:20]


def _rows_for_summary(rows):
    """工具调用转成一句话给摘要看；工具返回结果不进摘要。"""
    out = []
    for m in rows:
        role = m.get("role")
        if role == "user":
            out.append(m)
        elif role == "assistant":
            txt = _text(m.get("content")).strip()
            names = [((c or {}).get("function") or {}).get("name") for c in (m.get("tool_calls") or [])]
            names = [n for n in names if n]
            if names:
                txt = (txt + "\n" if txt else "") + "（我用了工具：" + "、".join(names) + "）"
            if txt:
                out.append({"role": "assistant", "content": txt})
    return out


async def _summarize(rows, stamps=None) -> str:
    """把一批消息压成一段滚动摘要；失败返回空串。"""
    try:
        return await summarizer.summarize_rollup(rows, stamps)
    except Exception:
        log.exception("滚动摘要生成失败")
        return ""


async def _shrink(summary: str) -> str:
    try:
        return await summarizer.shrink_rollup(summary)
    except Exception:
        log.exception("滚动摘要再压缩失败（保留原摘要）")
        return ""


def _assemble(systems, talk, cut: int, summary: str) -> list:
    new_messages = list(systems)
    if summary.strip():
        block = (
            "【我记得的，刚才更早一点我们聊过的（是我的回忆，不是原话；〔〕和月-日 时:分是事情真正发生的时间）】\n"
            + summary.strip()
        )
        new_messages.append({"role": "system", "content": block})
    new_messages.extend(talk[cut:])
    return new_messages


async def compress(messages, system_text: str, first_user: str) -> list:
    """返回压缩后的 messages。未超阈值时原样返回（对象不变）。"""
    if not config.ROLLING_TRIGGER:
        return messages

    systems, talk = [], []
    for m in messages or []:
        (systems if m.get("role") == "system" else talk).append(m)

    # 时间戳：每次都记，保证宝宝每条消息第一次出现的时间不丢
    ua_idx = [i for i, m in enumerate(talk) if m.get("role") in _TALK_ROLES]
    ua_stamps = _mark_seen([talk[i] for i in ua_idx])
    stamps_talk = {ua_idx[j]: v for j, v in ua_stamps.items()}

    _state_load()
    key = _key(system_text, first_user)
    st = _rolling.get(key) or {}
    cut = int(st.get("cut", 0) or 0)
    summary = st.get("summary") or ""
    # 历史被改过（删消息、换窗口复用同开头等）：作废，下次她发消息时重压
    if cut and (cut >= len(talk) or talk[cut].get("role") != "user" or st.get("fp") != _fp(talk, cut)):
        cut, summary = 0, ""
        _rolling.pop(key, None)

    last_is_user = bool(talk) and talk[-1].get("role") == "user"
    keep = max(1, config.ROLLING_KEEP)
    if last_is_user and len(talk) - cut > config.ROLLING_TRIGGER:
        # 新切点：剩下至少 keep 条、且落在宝宝消息上的最靠后位置
        new_cut = max((i for i in range(cut + 1, len(talk) - keep + 1)
                       if talk[i].get("role") == "user"), default=cut)
        if new_cut > cut:
            seg = talk[cut:new_cut]
            rows, row_stamps = [], {}
            for i, m in enumerate(seg):
                r = _rows_for_summary([m])
                if r:
                    if (cut + i) in stamps_talk:
                        row_stamps[len(rows)] = stamps_talk[cut + i]
                    rows.extend(r)
            new_summary = await _summarize(rows, row_stamps)
            if new_summary:
                if row_stamps:
                    ts = [row_stamps[i] for i in sorted(row_stamps)]
                    span = ts[0] if ts[0] == ts[-1] else f"{ts[0]} 至 {ts[-1]}"
                    new_summary = f"〔{span}〕\n{new_summary}"
                summary = (summary + "\n\n" + new_summary) if summary else new_summary
                if len(summary) > config.ROLLING_SUMMARY_MAX:
                    shorter = await _shrink(summary)
                    if shorter and len(shorter) < len(summary):
                        summary = shorter
                cut = new_cut
                _rolling[key] = {"summary": summary, "cut": cut, "fp": _fp(talk, cut), "ts": time.time()}
                _state_save()
            # 摘要失败：不推进切点、不丢内容，下次她发消息再试

    if cut <= 0:
        return messages
    if key in _rolling:
        _rolling[key]["ts"] = time.time()
    return _assemble(systems, talk, cut, summary)
