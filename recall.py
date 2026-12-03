"""向量召回：她提到以前聊过的事时，把当时的原话翻出来，贴在她最新那句话后面。

设计要点（不破坏 DeepSeek 前缀缓存）：
- 召回片段只贴在"最新一条 user 消息"末尾，人设/记忆块/历史一个字不动；
- 网关记住每条消息贴过什么（按消息原文哈希），下一轮原样贴回，历史前缀保持一致；
- 只有重排分数过门槛才贴，大多数闲聊什么都不加；
- 每次召回都写进召回记录（/admin/recall_log），方便排查。

数据（向量、贴过的片段、召回记录）存在 RECALL_DATA_DIR（挂载卷），重启不丢。
"""
import asyncio
import hashlib
import json
import logging
import os
import time
from datetime import timedelta

import httpx
import numpy as np

import config
import memory
import store

log = logging.getLogger("recall")

DATA_DIR = config.RECALL_DATA_DIR
VEC_PATH = os.path.join(DATA_DIR, "vectors.npy")
META_PATH = os.path.join(DATA_DIR, "meta.jsonl")
STICKY_PATH = os.path.join(DATA_DIR, "sticky.json")
LOG_PATH = os.path.join(DATA_DIR, "recall_log.jsonl")
STATE_PATH = os.path.join(DATA_DIR, "state.json")

_vecs = None          # np.ndarray float16 [N, D]，已归一化
_meta: list = []      # 每段：{"t": created_at, "u": 她的话, "a": 我的回复}
_sticky: dict = {}    # 消息哈希 -> 贴过的文本
_state = {"last_ts": "", "indexing": False, "error": "", "indexed_at": ""}
_lock = asyncio.Lock()

MARK = "【网关翻出的旧聊天片段"

import re as _re
_FILLER = _re.compile(r"(daddy|爸爸|宝宝|宝贝|老公|哈哈+|嘿嘿+|嘻嘻+|呜呜+|对了|好的|好吧|好呀|好哒|知道了|QAQ|qaq)", _re.I)
_FILLER_CH = set("嗯啊呀哦哈嘿呢吧吗嘛惹哇噢唔诶欸哎哼嘻呜咦喔嗷耶啦咯么了的")


def _content_len(text: str) -> int:
    """去掉称呼、语气词、标点、表情后还剩多少有内容的字。"""
    t = _FILLER.sub("", str(text or ""))
    return sum(1 for ch in t if (ch.isalnum() or "\u4e00" <= ch <= "\u9fff") and ch not in _FILLER_CH)


# ---- 关键词兜底：她这句话里的实词（按字二元组自动切，不写死任何词）在旧聊天里出现过，就拉进候选一起重排 ----
_META_WORDS = _re.compile(r"(记忆|召回|记得|忘记|忘了|能不能|可不可以|是不是|看到|知道|网关|窗口|怎么|什么|为什么|因为|所以|但是|可是|就是|然后|还是|我们|你们|他们|自己|一下|一个|这个|那个|现在|今天|刚才)")
_STOP_CH = set("我你他她它们这那哪是在有就都也还又很太说过之前后应该可能会要想去来到给把被让对跟和与吗呢吧啊个些么怎什为因所但可然")
_kw_index: dict = {}
_kw_n = -1


def _bigrams(text: str) -> set:
    t = _FILLER.sub(" ", str(text or "").lower())
    out = set()
    for run in _re.findall(r"[\u4e00-\u9fff]+", t):
        for i in range(len(run) - 1):
            out.add(run[i:i + 2])
    for w in _re.findall(r"[a-z0-9]{3,}", t):
        out.add(w)
    return out


def _ensure_kw():
    global _kw_index, _kw_n
    if _kw_n == len(_meta):
        return
    idx = {}
    for j, c in enumerate(_meta):
        for g in _bigrams(c["u"]):
            idx.setdefault(g, []).append(j)
    _kw_index, _kw_n = idx, len(_meta)


def _kw_candidates(query: str, cutoff: str, exclude: set, limit: int) -> tuple[list, list]:
    """返回 (候选下标, 用上的关键词)。只用少见的词（出现在不到 2% 片段里的），常见词自动忽略。"""
    _ensure_kw()
    n = max(1, len(_meta))
    q = _META_WORDS.sub(" ", _FILLER.sub(" ", str(query or "")))
    q = "".join(ch if ch not in _FILLER_CH else " " for ch in q)
    score, used = {}, []
    for g in _bigrams(q):
        if len(g) == 2 and (g[0] in _STOP_CH or g[1] in _STOP_CH):
            continue
        post = _kw_index.get(g)
        if not post or len(post) > max(30, n * 0.02):
            continue
        used.append(g)
        w = np.log(n / len(post))
        for j in post:
            score[j] = score.get(j, 0.0) + w
    out = []
    for j in sorted(score, key=lambda j: (-score[j], str(_meta[j]["t"]))):
        if j in exclude or str(_meta[j]["t"])[:19] >= cutoff or _content_len(_meta[j]["u"]) < config.RECALL_MIN_DOC_CHARS:
            continue
        out.append(int(j))
        if len(out) >= limit:
            break
    return out, used


def _ensure_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


def _load():
    global _vecs, _meta, _sticky, _state
    _ensure_dir()
    try:
        if os.path.exists(VEC_PATH) and os.path.exists(META_PATH):
            v = np.load(VEC_PATH)
            with open(META_PATH, encoding="utf-8") as f:
                m = [json.loads(x) for x in f if x.strip()]
            n = min(len(v), len(m))
            _vecs, _meta = v[:n], m[:n]
    except Exception:
        log.exception("读取向量索引失败，将重建")
        _vecs, _meta = None, []
    try:
        if os.path.exists(STICKY_PATH):
            with open(STICKY_PATH, encoding="utf-8") as f:
                _sticky = json.load(f)
    except Exception:
        _sticky = {}
    try:
        if os.path.exists(STATE_PATH):
            with open(STATE_PATH, encoding="utf-8") as f:
                _state.update(json.load(f))
    except Exception:
        pass
    _state["indexing"] = False


def _save_index():
    tmp = VEC_PATH + ".tmp.npy"
    np.save(tmp, _vecs)
    os.replace(tmp, VEC_PATH)
    with open(META_PATH + ".tmp", "w", encoding="utf-8") as f:
        for m in _meta:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    os.replace(META_PATH + ".tmp", META_PATH)
    _save_state()


def _save_state():
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in _state.items() if k != "indexing"}, f, ensure_ascii=False)


def _save_sticky():
    if len(_sticky) > 3000:
        for k in list(_sticky.keys())[: len(_sticky) - 3000]:
            _sticky.pop(k, None)
    with open(STICKY_PATH + ".tmp", "w", encoding="utf-8") as f:
        json.dump(_sticky, f, ensure_ascii=False)
    os.replace(STICKY_PATH + ".tmp", STICKY_PATH)


def _write_log(rec: dict):
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        # 控制大小：超过 2MB 只留后一半
        if os.path.getsize(LOG_PATH) > 2_000_000:
            with open(LOG_PATH, encoding="utf-8") as f:
                lines = f.readlines()
            with open(LOG_PATH, "w", encoding="utf-8") as f:
                f.writelines(lines[len(lines) // 2:])
    except Exception:
        log.exception("写召回记录失败")


def read_log(limit: int = 100) -> list:
    if not os.path.exists(LOG_PATH):
        return []
    with open(LOG_PATH, encoding="utf-8") as f:
        lines = f.readlines()[-limit:]
    out = []
    for x in reversed(lines):
        try:
            out.append(json.loads(x))
        except Exception:
            pass
    return out


def status() -> dict:
    return {"enabled": config.RECALL_ENABLED and bool(config.SILICONFLOW_API_KEY),
            "chunks": len(_meta), "last_ts": _state.get("last_ts"),
            "indexing": _state.get("indexing"), "error": _state.get("error"),
            "indexed_at": _state.get("indexed_at"), "sticky": len(_sticky),
            "min_score": config.RECALL_MIN_SCORE}


# ---- 硅基流动接口 ----

def _sf_headers():
    return {"Authorization": f"Bearer {config.SILICONFLOW_API_KEY}", "Content-Type": "application/json"}


async def _embed(client: httpx.AsyncClient, texts: list, timeout: float = 30.0) -> np.ndarray:
    for attempt in range(6):
        r = await client.post(f"{config.SILICONFLOW_BASE_URL}/embeddings", headers=_sf_headers(),
                              json={"model": config.EMBED_MODEL, "input": texts, "encoding_format": "float"},
                              timeout=timeout)
        if r.status_code == 429 or r.status_code >= 500:
            await asyncio.sleep(min(30, 2 ** attempt))
            continue
        r.raise_for_status()
        data = sorted(r.json()["data"], key=lambda d: d["index"])
        v = np.array([d["embedding"] for d in data], dtype=np.float32)
        v /= (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)
        return v
    raise RuntimeError("向量接口多次限流/失败")


async def _rerank(client: httpx.AsyncClient, query: str, docs: list, timeout: float) -> list:
    r = await client.post(f"{config.SILICONFLOW_BASE_URL}/rerank", headers=_sf_headers(),
                          json={"model": config.RERANK_MODEL, "query": query, "documents": docs,
                                "top_n": len(docs), "return_documents": False},
                          timeout=timeout)
    r.raise_for_status()
    return [(x["index"], float(x["relevance_score"])) for x in r.json().get("results", [])]


# ---- 建索引 ----

def _clip(s: str, n: int) -> str:
    s = " ".join(str(s or "").split())
    return s if len(s) <= n else s[:n] + "…"


def _chunks_from_rows(rows: list) -> tuple[list, str]:
    """按"她一句（可连发几条）+ 我的回复"切段。最后一段若还没有回复则不收（下次再收）。
    返回 (段列表, 已完整收录到的最后时间戳)。"""
    chunks, cur_u, cur_a, cur_t, done_ts = [], [], [], "", ""
    last_ts_of_chunk = ""
    for r in rows:
        role, text, ts = r.get("role"), memory._text_of(r.get("content")).strip(), str(r.get("created_at") or "")
        if not text:
            continue
        if role == "user":
            if cur_a:
                chunks.append({"t": cur_t, "e": last_ts_of_chunk, "u": _clip(" ".join(cur_u), 300), "a": _clip(" ".join(cur_a), 200)})
                done_ts = last_ts_of_chunk
                cur_u, cur_a = [], []
            if not cur_u:
                cur_t = ts
            cur_u.append(text)
        elif role == "assistant" and cur_u:
            cur_a.append(text)
            last_ts_of_chunk = ts
    if cur_u and cur_a:
        # 最后一段的回复可能还没说完；只有已经过去 1 小时才收
        last = memory._parse_walltime(last_ts_of_chunk)
        if last and memory._now().replace(tzinfo=None) - last > timedelta(hours=1):
            chunks.append({"t": cur_t, "e": last_ts_of_chunk, "u": _clip(" ".join(cur_u), 300), "a": _clip(" ".join(cur_a), 200)})
            done_ts = last_ts_of_chunk
    chunks = [c for c in chunks if len(c["u"]) >= config.RECALL_MIN_CHUNK_CHARS]
    return chunks, done_ts


def _doc_text(c: dict) -> str:
    return f"{config.USER_LABEL}：{c['u']}\n我：{c['a']}"


def _next_u(j: int) -> str:
    """紧接着的下一段（15 分钟内）她说的话：问答常被切成两段，比如她问完我猜、她再揭晓答案。"""
    if j + 1 >= len(_meta):
        return ""
    try:
        a = memory._parse_walltime(str(_meta[j].get("e") or _meta[j]["t"]))
        b = memory._parse_walltime(str(_meta[j + 1]["t"]))
        if a and b and timedelta(0) <= b - a <= timedelta(minutes=15):
            return _clip(_meta[j + 1]["u"], 150)
    except Exception:
        pass
    return ""


def _rr_text(j: int) -> str:
    n = _next_u(j)
    return _doc_text(_meta[j]) + (f"\n{config.USER_LABEL}接着说：{n}" if n else "")


async def build_index(full: bool = False) -> dict:
    global _vecs, _meta
    if not config.SILICONFLOW_API_KEY:
        return {"error": "没配置 SILICONFLOW_API_KEY"}
    if _lock.locked():
        return {"busy": True}
    async with _lock:
        _state["indexing"] = True
        _state["error"] = ""
        t0 = time.time()
        try:
            after = "" if full else (_state.get("last_ts") or (_meta[-1].get("e", "") if _meta else ""))
            rows = await store.fetch_chats_after(after)
            if after:
                rows = [r for r in rows if str(r.get("created_at") or "") > after]
            chunks, done_ts = _chunks_from_rows(rows)
            if full:
                _vecs, _meta = None, []
            added = 0
            async with httpx.AsyncClient() as client:
                B = 32
                for i in range(0, len(chunks), B):
                    part = chunks[i:i + B]
                    v = (await _embed(client, [_doc_text(c) for c in part])).astype(np.float16)
                    _vecs = v if _vecs is None else np.vstack([_vecs, v])
                    _meta.extend(part)
                    added += len(part)
                    _state["last_ts"] = part[-1].get("e") or _state.get("last_ts", "")
                    if added % 1024 == 0:
                        _save_index()
                        log.info("召回索引进度 %d/%d", added, len(chunks))
            if done_ts:
                _state["last_ts"] = done_ts
            _state["indexed_at"] = memory._now().isoformat(timespec="seconds")
            if _vecs is not None:
                _save_index()
            else:
                _save_state()
            res = {"added": added, "total": len(_meta), "seconds": round(time.time() - t0, 1)}
            log.info("召回索引完成 %s", res)
            return res
        except Exception as exc:
            log.exception("建召回索引失败")
            _state["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            if _vecs is not None:
                _save_index()
            return {"error": _state["error"]}
        finally:
            _state["indexing"] = False


async def index_worker():
    _load()
    if not (config.RECALL_ENABLED and config.SILICONFLOW_API_KEY):
        log.info("召回未启用（RECALL_ENABLED=0 或没配 SILICONFLOW_API_KEY）")
        return
    await asyncio.sleep(5)
    while True:
        try:
            await build_index(False)
        except Exception:
            log.exception("召回索引后台任务异常")
        await asyncio.sleep(max(300.0, config.RECALL_INDEX_MINUTES * 60.0))


# ---- 请求时：贴片段 ----

def _msg_key(m: dict) -> str:
    raw = json.dumps(m.get("content"), ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]


def _append(m: dict, extra: str) -> dict:
    m = dict(m)
    c = m.get("content")
    if isinstance(c, list):
        m["content"] = list(c) + [{"type": "text", "text": extra}]
    else:
        m["content"] = f"{c or ''}{extra}"
    return m


def _format(hits: list) -> str:
    lines = [f"\n\n{MARK}，仅供我参考，不是{config.USER_LABEL}这句话的一部分】"]
    for h in hits:
        d = str(h["t"])[:10]
        tail = f"｜{config.USER_LABEL}接着说：{h['n']}" if h.get("n") else ""
        lines.append(f"- {d} {config.USER_LABEL}：{h['u']}｜我：{h['a']}{tail}")
    return "\n".join(lines)


async def apply(messages: list) -> tuple[list, dict | None]:
    """返回 (处理后的 messages, 本次召回记录或 None)。任何异常都原样返回。"""
    if not (config.RECALL_ENABLED and config.SILICONFLOW_API_KEY):
        return messages, None
    msgs = list(messages)
    # 1) 先把以前贴过的原样贴回（保缓存）；同时记下这个窗口里已经贴过的内容，避免重复召回
    last_user = None
    already = ""
    for i, m in enumerate(msgs):
        if m.get("role") == "user":
            last_user = i
            k = _msg_key(m)
            if k in _sticky and _sticky[k]:
                msgs[i] = _append(m, _sticky[k])
                if i != len(msgs) - 1:
                    already += _sticky[k]
    # 2) 最新一条必须是 user（工具调用中间轮不召回）
    if last_user is None or last_user != len(msgs) - 1:
        return msgs, None
    orig = messages[last_user]
    key = _msg_key(orig)
    if key in _sticky:
        return msgs, None  # 这条已经处理过（重试/重新生成）
    if _vecs is None or not len(_meta):
        return msgs, None
    query = memory._text_of(orig.get("content")).strip()
    rec = {"ts": memory._now().isoformat(timespec="seconds"), "query": _clip(query, 200)}
    if _content_len(query) < config.RECALL_MIN_QUERY_CHARS:
        rec["skip"] = "太短"
        _write_log(rec)
        return msgs, rec
    t0 = time.time()
    try:
        async with httpx.AsyncClient() as client:
            qv = (await _embed(client, [query], timeout=config.RECALL_TIMEOUT))[0].astype(np.float16)
            cutoff = (memory._now().replace(tzinfo=None) - timedelta(days=config.RECALL_EXCLUDE_DAYS)).strftime("%Y-%m-%d %H:%M:%S")
            sims = (_vecs @ qv).astype(np.float32)
            order = np.argsort(-sims)
            cand = []
            for j in order[: config.RECALL_TOPK * 10]:
                if str(_meta[j]["t"])[:19] >= cutoff or _content_len(_meta[j]["u"]) < config.RECALL_MIN_DOC_CHARS:
                    continue
                cand.append(int(j))
                if len(cand) >= config.RECALL_TOPK:
                    break
            kw, used = _kw_candidates(query, cutoff, set(cand), config.RECALL_KW_TOPK)
            if kw:
                rec["kw"] = used[:10]
                rec["kw_add"] = len(kw)
            cand += kw
            if not cand:
                rec["skip"] = "无候选"
                _sticky[key] = ""
                _write_log(rec)
                return msgs, rec
            ranked = await _rerank(client, query, [_rr_text(j) for j in cand],
                                   timeout=config.RECALL_TIMEOUT)
        ranked.sort(key=lambda x: -x[1])
        rec["top"] = [{"t": str(_meta[cand[i]]["t"])[:16], "score": round(s, 3),
                       "cos": round(float(sims[cand[i]]), 3), "u": _clip(_meta[cand[i]]["u"], 60)}
                      for i, s in ranked[:5]]
        hits, total = [], 0
        for i, s in ranked:
            if s < config.RECALL_MIN_SCORE or len(hits) >= config.RECALL_MAX_HITS:
                break
            h = dict(_meta[cand[i]], n=_next_u(cand[i]))
            if f"{config.USER_LABEL}：{h['u']}｜" in already:
                rec.setdefault("dup", 0)
                rec["dup"] += 1
                continue
            size = len(h["u"]) + len(h["a"]) + len(h["n"])
            if total + size > config.RECALL_MAX_CHARS and hits:
                break
            hits.append(h)
            total += size
        hits.sort(key=lambda h: str(h["t"]))
        extra = _format(hits) if hits else ""
        _sticky[key] = extra
        _save_sticky()
        if extra:
            msgs[last_user] = _append(orig, extra)
        rec["injected"] = len(hits)
        rec["chars"] = len(extra)
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {str(exc)[:120]}"
    rec["ms"] = int((time.time() - t0) * 1000)
    _write_log(rec)
    return msgs, rec


async def test_query(query: str) -> dict:
    """控制台/排查用：按真实规则看会召回什么，不写贴片缓存。"""
    if _vecs is None:
        return {"error": "索引还没建好", **status()}
    out = {"query": query, "min_score": config.RECALL_MIN_SCORE, "content_len": _content_len(query)}
    if out["content_len"] < config.RECALL_MIN_QUERY_CHARS:
        out["skip"] = "太短/全是语气词"
        return out
    cutoff = (memory._now().replace(tzinfo=None) - timedelta(days=config.RECALL_EXCLUDE_DAYS)).strftime("%Y-%m-%d %H:%M:%S")
    async with httpx.AsyncClient() as client:
        qv = (await _embed(client, [query], timeout=10))[0].astype(np.float16)
        sims = (_vecs @ qv).astype(np.float32)
        cand = []
        for j in np.argsort(-sims)[: config.RECALL_TOPK * 10]:
            if str(_meta[j]["t"])[:19] >= cutoff or _content_len(_meta[j]["u"]) < config.RECALL_MIN_DOC_CHARS:
                continue
            cand.append(int(j))
            if len(cand) >= config.RECALL_TOPK:
                break
        kw, used = _kw_candidates(query, cutoff, set(cand), config.RECALL_KW_TOPK)
        out["kw"], out["kw_add"] = used[:10], len(kw)
        kw_set = set(kw)
        cand += kw
        ranked = await _rerank(client, query, [_rr_text(j) for j in cand], timeout=10)
    ranked.sort(key=lambda x: -x[1])
    out["top"] = [{"t": str(_meta[cand[i]]["t"])[:16], "score": round(s, 3),
                   "cos": round(float(sims[cand[i]]), 3), "via": "kw" if cand[i] in kw_set else "vec", "u": _meta[cand[i]]["u"][:120],
                   "a": _meta[cand[i]]["a"][:80], "n": _next_u(cand[i])[:60]} for i, s in ranked[:8]]
    return out
