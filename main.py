"""记忆网关入口。

工作方式：
- App 里 DeepSeek 供应商只把 API 地址改成网关域名，其余一切照旧；
- 网关把请求原样透传给 DeepSeek（流式、思考链 reasoning_content、工具调用，一个字节不改）；
- 唯一的改动：检测到"新窗口"时把分段式记忆注入 system，且窗口期间冻结，
  不破坏 DeepSeek 的前缀缓存。
- 新增：窗口内滚动压缩——上下文太长时把老消息压成摘要，防止越聊越卡。
"""
import asyncio
import contextlib
import hmac
import json
import logging
import os
import time
from datetime import timedelta

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route

import config
import cost
import memory
import recall
import promises
import study
import patrol
import worker_notes
import hark_inbox
import hark_diary
import ob_client
import rolling
import store
import summarizer

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
log = logging.getLogger("gateway")


def _check_gateway(request: Request) -> bool:
    if not config.GATEWAY_KEY:
        return True  # 没配 Key 就不拦（不推荐）
    raw = request.headers.get("authorization", "")
    token = raw.split(" ", 1)[-1].strip() if " " in raw else raw.strip()
    return hmac.compare_digest(token, config.GATEWAY_KEY)


def _check_admin(request: Request) -> bool:
    secret = config.ADMIN_SECRET
    if not secret:
        return True
    # 支持浏览器直接访问：?key=管理钥匙
    if hmac.compare_digest(request.query_params.get("key", ""), secret):
        return True
    raw = request.headers.get("authorization", "")
    token = raw.split(" ", 1)[-1].strip() if " " in raw else raw.strip()
    return hmac.compare_digest(token, secret)


def _inject_system(messages: list, block: str) -> list:
    """把记忆块追加到第一条 system 消息后面（不覆盖人设，只在其后补充）。"""
    msgs = [dict(m) for m in messages]
    for i, m in enumerate(msgs):
        if m.get("role") == "system":
            base = memory._text_of(m.get("content")).rstrip()
            msgs[i]["content"] = f"{base}\n\n{block}" if base else block
            return msgs
    msgs.insert(0, {"role": "system", "content": block})
    return msgs


# ---- 请求透视（诊断用：只记数字和构成，不存任何聊天内容） ----
_xray: list = []  # 最近若干条经过网关的请求统计


def _content_stats(content) -> tuple:
    """返回 (文本字符数, 非文本分片数)。图片/音频等非文本分片也占token。"""
    if isinstance(content, str):
        return len(content), 0
    if isinstance(content, list):
        chars, nontext = 0, 0
        for p in content:
            if isinstance(p, dict):
                if p.get("type") == "text":
                    chars += len(p.get("text") or "")
                else:
                    nontext += 1
            elif isinstance(p, str):
                chars += len(p)
        return chars, nontext
    return 0, 0


def _xray_base(payload: dict, messages: list) -> dict:
    msgs, reasoning_msgs, reasoning_chars = [], 0, 0
    total_chars, total_nontext = 0, 0
    for m in messages or []:
        chars, nontext = _content_stats(m.get("content"))
        rc = str(m.get("reasoning_content") or "")
        total_chars += chars
        total_nontext += nontext
        if rc:
            reasoning_msgs += 1
            reasoning_chars += len(rc)
        msgs.append({"role": str(m.get("role") or "?"), "chars": chars,
                     "nontext_parts": nontext, "reasoning_chars": len(rc)})
    tools = payload.get("tools") or []
    return {
        "ts": memory._now().isoformat(timespec="seconds"),
        "model": payload.get("model"),
        "stream": bool(payload.get("stream")),
        "n_messages": len(messages or []),
        "total_message_chars": total_chars,
        "total_nontext_parts": total_nontext,
        "messages": msgs,
        "reasoning_messages": reasoning_msgs,
        "reasoning_chars": reasoning_chars,
        "tools_count": len(tools),
        "tools_chars": len(json.dumps(tools, ensure_ascii=False)) if tools else 0,
        "tools": sorted(
            [{"name": str(((t.get("function") or {}).get("name")) or t.get("name") or "?"),
              "chars": len(json.dumps(t, ensure_ascii=False))} for t in tools if isinstance(t, dict)],
            key=lambda x: -x["chars"]),
        "injected_block_chars": None,
    }


# ---- 普通接口 ----

async def index(_: Request):
    # 最小化公开信息：任何细节都可能帮扫描器确认服务价值与活跃时段
    return JSONResponse({"ok": True}, headers={"Cache-Control": "no-store"})


async def admin_status(request: Request):
    if not _check_admin(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    supabase_on = config.supabase_ready()
    longterm_chars = None
    dailies = []
    last_refresh = None
    if supabase_on:
        try:
            lt = await store.get_longterm()
            longterm_chars = len((lt or "").strip())
            min_day = (memory._now() - timedelta(days=config.RECENT_DAYS - 1)).strftime("%Y-%m-%d")
            dailies = await store.get_recent_dailies(min_day)
            last_refresh = await store.get_state("last_refresh")
        except Exception:
            log.exception("状态页读取失败")
    return JSONResponse({
        "ok": True,
        "说明": "记忆网关运行中。开窗自动注入：近期每日 + 月/季/年概览 + 长期记忆 + 上个窗口原文。",
        "deepseek_configured": config.deepseek_ready(),
        "supabase_configured": supabase_on,
        "ob_configured": bool(config.OB_MCP_URL),
        "summary_model": config.SUMMARY_MODEL,
        "longterm_chars": longterm_chars,
        "retire_longterm": config.RETIRE_LONGTERM,
        "recent_daily": [{"date": d.get("scope"), "chars": len(d.get("content") or "")} for d in dailies],
        "cached_windows": len(memory._windows),
        "last_refresh": last_refresh,
    }, headers={"Cache-Control": "no-store"})


async def models_endpoint(_: Request):
    if not config.deepseek_ready():
        return JSONResponse({"object": "list", "data": []})
    client = _get_shared_client()
    r = await client.get(f"{config.DEEPSEEK_BASE_URL}/models",
                         headers={"Authorization": f"Bearer {config.DEEPSEEK_API_KEY}"})
    return Response(r.content, status_code=r.status_code, media_type="application/json",
                    headers={"Cache-Control": "no-store"})


# ---- 对话代理（核心） ----

# 全局共享 httpx 客户端：所有请求复用连接池，TLS 握手只做一次。
# 直连快而网关慢的主因就是这里每次请求都新建+关闭客户端（每条消息多一次 TLS 握手）。
_shared_client: httpx.AsyncClient | None = None


def _get_shared_client() -> httpx.AsyncClient:
    global _shared_client
    if _shared_client is None or _shared_client.is_closed:
        timeout = httpx.Timeout(connect=30, read=config.UPSTREAM_READ_TIMEOUT, write=30, pool=30)
        _shared_client = httpx.AsyncClient(timeout=timeout, http2=False)
    return _shared_client


async def chat_completions(request: Request):
    if not _check_gateway(request):
        return JSONResponse({"error": {"message": "Unauthorized：网关 Key 不对"}}, status_code=401)
    if not config.deepseek_ready():
        return JSONResponse({"error": {"message": "网关没配置 DEEPSEEK_API_KEY"}}, status_code=500)
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": {"message": "Invalid JSON"}}, status_code=400)

    messages = list(payload.get("messages") or [])
    _activity["last"] = time.time()
    info = memory.analyze_messages(messages)
    xrec = _xray_base(payload, messages)
    if info["first_user"]:
        try:
            block, wkey = await memory.get_window_block(info["first_user"], info["assistant_count"])
            if block:
                total_chars = sum(len(memory._text_of(x.get("content"))) for x in messages)
                log.info("开窗注入：块 %d 字符；请求 %d 条消息 / %d 字符；窗口 %s",
                         len(block), len(messages), total_chars, wkey)
        except Exception:
            log.exception("窗口记忆装配异常")
            block = None
        if block:
            payload["messages"] = _inject_system(messages, block)
            xrec["injected_block_chars"] = len(block)
            log.info("窗口 %s 注入记忆 %d 字（历史 assistant 消息 %d 条）",
                     wkey, len(block), info["assistant_count"])
    _xray.append(xrec)
    del _xray[:-10]

    # 向量召回：只贴在最新一条用户消息后面，贴过的下一轮原样贴回（不破坏前缀缓存）
    try:
        payload["messages"], rrec = await recall.apply(payload.get("messages") or messages)
        if rrec:
            xrec["recall"] = {k: rrec.get(k) for k in ("injected", "chars", "skip", "error", "ms")}
    except Exception:
        log.exception("向量召回失败（本次不贴）")

    # 约定提醒：到了说好的时候，贴在她这句话后面（和召回一样贴过原样贴回，保缓存）
    try:
        payload["messages"], prec = await promises.apply(messages, payload.get("messages") or messages)
        if prec:
            xrec["promise"] = prec
    except Exception:
        log.exception("约定提醒失败（本次不贴）")

    # 学习睡醒提示：睡醒后第一句贴一句「帮她定今天计划」（和约定提醒一样贴过原样贴回，不碰 system 块）
    try:
        payload["messages"], shint = await study.wake_hint(messages, payload.get("messages") or messages)
        if shint:
            xrec["study_hint"] = True
    except Exception:
        log.exception("学习睡醒提示失败（本次不贴）")

    # 打工AI 的小纸条：有新报告就贴在她这句话后面（贴过原样贴回，保缓存）
    try:
        payload["messages"] = worker_notes.apply(messages, payload.get("messages") or messages)
    except Exception:
        log.exception("打工小纸条失败（本次不贴）")

    # 窗口内滚动压缩：上下文太长时压掉最老的一批，防止越聊越卡/超时断流
    try:
        payload["messages"] = await rolling.compress(
            payload["messages"], info["system"], info["first_user"]
        )
    except Exception:
        log.exception("滚动压缩失败（本次请求将原样转发）")

    want_stream = bool(payload.get("stream", False))
    started = cost.datetime.now(cost.TZ)
    if started.year not in cost._holidays:
        asyncio.create_task(cost.ensure_holidays(started.year))
    model_name = str(payload.get("model") or "")
    target = f"{config.DEEPSEEK_BASE_URL}/chat/completions"
    headers = {"Authorization": f"Bearer {config.DEEPSEEK_API_KEY}",
               "Content-Type": "application/json"}
    client = _get_shared_client()  # 复用全局连接池，不新建不关闭

    if not want_stream:
        worker_notes.begin()
        try:
            r = await client.post(target, headers=headers, json=payload)
        except Exception as exc:
            worker_notes.end()
            log.exception("上游请求失败")
            return JSONResponse({"error": {"message": f"上游请求失败: {type(exc).__name__}"}}, status_code=502)
        worker_notes.end()
        try:
            if r.status_code < 400:
                crec = cost.record(model_name, (r.json() or {}).get("usage") or {}, "聊天", started)
                if crec:
                    xrec["cost"] = crec
        except Exception:
            log.exception("记账失败")
        return Response(r.content, status_code=r.status_code, media_type="application/json",
                        headers={"Cache-Control": "no-store"})

    async def relay():
        queue: asyncio.Queue = asyncio.Queue()
        _DONE = object()

        async def pump():
            try:
                async with client.stream("POST", target, headers=headers, json=payload) as resp:
                    if resp.status_code >= 400:
                        body = (await resp.aread()).decode("utf-8", errors="replace")[:500]
                        err = {"error": {"message": f"上游 DeepSeek HTTP {resp.status_code}: {body}"}}
                        await queue.put(f"data: {json.dumps(err, ensure_ascii=False)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                        return
                    # 逐字节原样转发：流式、思考链、工具调用全部不动。
                    tail = b""
                    async for chunk in resp.aiter_bytes():
                        await queue.put(chunk)
                        tail = (tail + chunk)[-65536:]
                    try:
                        u = cost.usage_from_sse(tail)
                        crec = cost.record(model_name, u, "聊天", started) if u else None
                        if crec:
                            xrec["cost"] = crec
                        else:
                            xrec["cost"] = {"error": "上游流里没带 usage"}
                    except Exception:
                        log.exception("记账失败")
            except Exception as exc:
                log.exception("流式转发中断")
                err = {"error": {"message": f"网关到上游的连接中断: {type(exc).__name__}"}}
                await queue.put(f"data: {json.dumps(err, ensure_ascii=False)}\n\ndata: [DONE]\n\n".encode("utf-8"))
            finally:
                await queue.put(_DONE)

        pump_task = asyncio.create_task(pump())
        worker_notes.begin()
        try:
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    # 上游静默（思考/工具执行）期间发 SSE 注释帧保活：
                    # 防止 Sealos ingress 等中间层因空闲超时 RST 连接
                    # (客户端表现为 stream was reset: PROTOCOL_ERROR)。
                    # SSE 标准规定冒号开头的行为注释，客户端解析时自动忽略。
                    yield b": ping\n\n"
                    continue
                if item is _DONE:
                    break
                yield item
        finally:
            pump_task.cancel()
            worker_notes.end()
        # 不 close 客户端：全局复用，留给下一个请求

    return StreamingResponse(relay(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ---- 管理接口 ----

async def admin_memory(request: Request):
    if not _check_admin(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    longterm = await store.get_longterm()
    min_day = (memory._now() - timedelta(days=config.RECENT_DAYS - 1)).strftime("%Y-%m-%d")
    dailies = await store.get_recent_dailies(min_day)
    monthlies = await store.get_memories("monthly", "", 50, desc=True)
    quarterlies = await store.get_memories("quarterly", "", 50, desc=True)
    yearlies = await store.get_memories("yearly", "", 50, desc=True)
    latest = await store.get_recent_dailies("0000-00-00", limit=10)
    absorbed_until = await store.get_state("absorbed_until")
    last_refresh = await store.get_state("last_refresh")
    last_errors = await store.get_state("last_errors")
    profile_row = await store.get_memory("profile", "")
    profile = (profile_row or {}).get("content") or "" if profile_row else None
    rules_row = await store.get_memory("core_rules", "")
    core_rules = (rules_row or {}).get("content") or "" if rules_row else None
    milestones = await store.get_memories("milestone", "", 500, desc=False)
    thread_rows = await store.get_memories("thread", "", 200, desc=False)
    threads = memory._all_thread_items(thread_rows)
    rough_rows = await store.get_all_roughs(limit=400)
    roughs = []
    for m in rough_rows:
        try:
            imp = int(json.loads(m.get("meta") or "{}").get("importance") or 0)
        except Exception:
            imp = 0
        roughs.append({"scope": m.get("scope"), "content": m.get("content"), "importance": imp or 3})
    return JSONResponse({
        "longterm": longterm,
        "profile": profile,
        "profile_chars": len(profile or ""),
        "core_rules": core_rules,
        "core_rules_chars": len(core_rules or ""),
        "milestones": [{"scope": m.get("scope"), "content": m.get("content")} for m in milestones],
        "milestone_count": len(milestones),
        "threads": [{"scope": t["scope"], "content": t["content"], "opened": t["opened"], "status": t["status"]} for t in threads],
        "roughs": roughs,
        "last_errors": last_errors,
        "longterm_chars": len((longterm or "").strip()),
        "retire_longterm": config.RETIRE_LONGTERM,
        "recent_daily": [{"date": d.get("scope"), "content": d.get("content")} for d in dailies],
        "monthlies": [{"scope": m.get("scope"), "content": m.get("content")} for m in monthlies],
        "quarterlies": [{"scope": q.get("scope"), "content": q.get("content")} for q in quarterlies],
        "yearlies": [{"scope": y.get("scope"), "content": y.get("content")} for y in yearlies],
        "latest_daily": [{"date": d.get("scope"), "chars": len(d.get("content") or "")} for d in latest],
        "absorbed_until": absorbed_until,
        "last_refresh": last_refresh,
    }, headers={"Cache-Control": "no-store"})


async def admin_refresh(request: Request):
    if not _check_admin(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    try:
        days = int(request.query_params.get("days", "0"))
    except Exception:
        days = 0
    try:
        seeded = await memory.seed_from_ob_if_empty()
    except Exception:
        log.exception("OB 搬运失败")
        seeded = False
    try:
        stats = await memory.refresh_once(days)
    except Exception as exc:
        log.exception("手动刷新失败")
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)
    return JSONResponse({"ok": True, "ob_seeded": seeded, **stats})


async def admin_restyle(request: Request):
    """把旧格式的长期记忆改写为第一人称（称呼统一为 USER_LABEL）。"""
    if not _check_admin(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    try:
        existing = (await store.get_longterm() or "").strip()
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"读取失败: {exc}"}, status_code=500)
    if not existing:
        return JSONResponse({"ok": False, "error": "长期记忆为空，无需改写"})
    try:
        text = await summarizer.restyle_longterm(existing)
    except Exception as exc:
        log.exception("长期记忆改写失败")
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)
    if not text.strip():
        return JSONResponse({"ok": False, "error": "模型返回了空内容，未做修改"})
    try:
        await store.set_memory("longterm", "", text, {"source": "restyle"})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"保存失败: {exc}"}, status_code=500)
    return JSONResponse({"ok": True, "before_chars": len(existing), "after_chars": len(text)})


async def admin_regenerate(request: Request):
    """定向重总结某一层的一个周期（只动指定周期，不影响其他日期）。

    参数: kind=daily|monthly|quarterly|yearly, scope=日期/月/季/年
    """
    if not _check_admin(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    kind = request.query_params.get("kind", "").strip()
    scope = request.query_params.get("scope", "").strip()
    if not kind or not scope:
        return JSONResponse({"ok": False, "error": "缺少 kind / scope 参数"}, status_code=400)
    try:
        result = await memory.regenerate(kind, scope)
    except Exception as exc:
        log.exception("定向重总结失败 kind=%s scope=%s", kind, scope)
        return JSONResponse({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status_code=500)
    return JSONResponse(result)


async def admin_profile_summarize(request: Request):
    """启动宝宝画像总结后台任务（手动触发，同一时间只允许一个）。force=1 = 全量重跑。"""
    if not _check_admin(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    force = request.query_params.get("force", "").strip().lower() in ("1", "true", "yes")
    result = memory.start_profile_task(force=force)
    return JSONResponse(result, status_code=200 if result.get("ok") else 409)


async def admin_profile_status(request: Request):
    """轮询画像总结进度：running/phase/done/total/error/chars。"""
    if not _check_admin(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    return JSONResponse(memory.profile_status(), headers={"Cache-Control": "no-store"})


async def admin_import_core_rules(request: Request):
    """从 OB 手动拉取核心准则订桶（逐字，0 LLM），存为「我们的约定」独立模块。"""
    if not _check_admin(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    result = await memory.import_core_rules()
    return JSONResponse(result, status_code=200 if result.get("ok") else 400)


async def admin_milestones_scan(request: Request):
    """大事识别：mode=full 全量（覆盖重写）/ incremental 增量（挂在刷新流程里也会自动跑）。"""
    if not _check_admin(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    mode = request.query_params.get("mode", "incremental").strip().lower()
    try:
        if mode == "full":
            result = await memory.milestone_scan_full()
        else:
            result = await memory.milestone_scan_incremental(auto=False)
    except Exception as exc:
        log.exception("大事识别失败 mode=%s", mode)
        return JSONResponse({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status_code=500)
    return JSONResponse(result, status_code=200 if result.get("ok") else 400)


async def admin_milestones_delete(request: Request):
    """删除一条大事（控制台人工清理误判用）。"""
    if not _check_admin(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    scope = request.query_params.get("scope", "").strip()
    if not scope:
        return JSONResponse({"ok": False, "error": "缺少 scope 参数"}, status_code=400)
    try:
        deleted = await store.delete_memory("milestone", scope)
    except Exception as exc:
        log.exception("删除大事失败 scope=%s", scope)
        return JSONResponse({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status_code=500)
    return JSONResponse({"ok": bool(deleted), "scope": scope})


async def admin_thread_close(request: Request):
    """手动闭环一条开放线索（控制台用）：status 置为 resolved，内容保留。"""
    if not _check_admin(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    scope = request.query_params.get("scope", "").strip()
    if not scope:
        return JSONResponse({"ok": False, "error": "缺少 scope 参数"}, status_code=400)
    try:
        row = await store.get_memory("thread", scope)
    except Exception as exc:
        log.exception("读取线索失败 scope=%s", scope)
        return JSONResponse({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status_code=500)
    if not row:
        return JSONResponse({"ok": False, "error": "线索不存在"}, status_code=404)
    try:
        meta = json.loads(row.get("meta") or "{}")
    except Exception:
        meta = {}
    meta.update({"status": "resolved", "closed": memory._now().strftime("%Y-%m-%d"), "closed_by": "admin"})
    try:
        await store.set_memory("thread", scope, row.get("content") or "", meta)
    except Exception as exc:
        log.exception("闭环线索失败 scope=%s", scope)
        return JSONResponse({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status_code=500)
    return JSONResponse({"ok": True, "scope": scope, "status": "resolved"})


async def admin_memory_edit(request: Request):
    """控制台编辑记忆模块：kind=profile/core_rules 整篇覆盖；kind=milestone 需带 scope（可编辑/新增）。"""
    if not _check_admin(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "JSON 解析失败"}, status_code=400)
    kind = (body.get("kind") or "").strip()
    content = (body.get("content") or "").strip()
    edited_at = memory._now().strftime("%Y-%m-%d %H:%M")
    if kind in ("profile", "core_rules"):
        try:
            await store.set_memory(kind, "", content, {"source": "admin_edit", "edited_at": edited_at})
        except Exception as exc:
            log.exception("控制台编辑 %s 失败", kind)
            return JSONResponse({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status_code=500)
        log.info("控制台编辑 %s（%d 字）", kind, len(content))
        return JSONResponse({"ok": True, "kind": kind, "chars": len(content)})
    if kind == "milestone":
        scope = (body.get("scope") or "").strip()
        if not scope:
            return JSONResponse({"ok": False, "error": "kind=milestone 需要带 scope"}, status_code=400)
        try:
            await store.set_memory("milestone", scope, content, {"source": "admin_edit", "edited_at": edited_at})
        except Exception as exc:
            log.exception("控制台编辑 milestone 失败 scope=%s", scope)
            return JSONResponse({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status_code=500)
        log.info("控制台编辑 milestone %s（%d 字）", scope, len(content))
        return JSONResponse({"ok": True, "kind": "milestone", "scope": scope, "chars": len(content)})
    return JSONResponse({"ok": False, "error": "kind 必须是 profile / core_rules / milestone"}, status_code=400)


async def admin_import_ob(request: Request):
    if not _check_admin(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    if not config.OB_MCP_URL:
        return JSONResponse({"ok": False, "error": "OB_MCP_URL 未配置"})
    mode = request.query_params.get("mode", "auto")
    try:
        text = (await ob_client.fetch_breath()).strip()
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"OB 读取失败: {exc}"})
    if not text:
        return JSONResponse({"ok": False, "error": "OB 返回了空内容"})
    existing = ""
    try:
        existing = (await store.get_longterm() or "").strip()
    except Exception:
        pass
    if existing and mode != "replace":
        return JSONResponse({
            "ok": False,
            "ob_fetched_chars": len(text),
            "hint": "长期记忆已有内容。确认要覆盖请用 /admin/import_ob?mode=replace&key=... （会丢掉网关自己总结的内容！）",
        })
    try:
        await store.set_memory("longterm", "", text, {"source": "ombre_breath_verbatim"})
    except Exception as exc:
        return JSONResponse({"ok": False, "ob_fetched_chars": len(text), "error": f"保存失败: {exc}"})
    return JSONResponse({"ok": True, "ob_fetched_chars": len(text), "saved": True, "mode": mode})


async def admin_preview(request: Request):
    if not _check_admin(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    hint = request.query_params.get("first_user", "")
    try:
        result = await memory.build_preview(hint)
    except Exception as exc:
        log.exception("预览失败")
        result = {"error": str(exc)}
    return JSONResponse(result, headers={"Cache-Control": "no-store"})


async def debug_xray(request: Request):
    """请求透视：最近若干条经过网关的请求构成（只含数字，不含聊天内容）。

    鉴权：网关 Key（Authorization: Bearer）或管理钥匙（?key=）均可。
    """
    if not (_check_gateway(request) or _check_admin(request)):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    return JSONResponse({"recent": _xray}, headers={"Cache-Control": "no-store"})


async def admin_recall_log(request: Request):
    if not _check_admin(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    try:
        limit = int(request.query_params.get("limit", "100"))
    except Exception:
        limit = 100
    return JSONResponse({"status": recall.status(), "log": recall.read_log(max(1, min(limit, 1000)))},
                        headers={"Cache-Control": "no-store"})


async def admin_recall_test(request: Request):
    if not _check_admin(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    q = request.query_params.get("q", "").strip()
    if not q:
        return JSONResponse({"error": "缺少 ?q="}, status_code=400)
    try:
        return JSONResponse(await recall.test_query(q))
    except Exception as exc:
        return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=500)


async def admin_work(request: Request):
    """打工的工作日记（打工AI 写在 data/work_diary.json）。"""
    if not _check_admin(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    try:
        import json as _j
        with open(os.path.join(config.RECALL_DATA_DIR, "work_diary.json"), encoding="utf-8") as f:
            d = _j.load(f)
    except Exception:
        d = {"now": None, "events": [], "days": []}
    # 打工的花费：打工AI 记原始 usage，这里按同一张价目表算钱
    await cost.ensure_holidays(cost.datetime.now(cost.TZ).year)
    today = cost.datetime.now(cost.TZ).date()
    by_day: dict = {}
    try:
        with open(os.path.join(config.RECALL_DATA_DIR, "worker_cost.jsonl"), encoding="utf-8") as f:
            for line in f:
                try:
                    r = _j.loads(line)
                    when = cost.datetime.strptime(r["ts"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=cost.TZ)
                    if (today - when.date()).days >= 7:
                        continue
                    c = cost.compute(r.get("model") or "deepseek-flash", r.get("usage") or {}, when)
                    x = by_day.setdefault(r["ts"][:10], {"n": 0, "yuan": 0.0, "hit": 0, "miss": 0})
                    x["n"] += 1; x["yuan"] += c["yuan"]; x["hit"] += c["hit"]; x["miss"] += c["miss"]
                except Exception:
                    continue
    except FileNotFoundError:
        pass
    for x in by_day.values():
        x["yuan"] = round(x["yuan"], 5)
        x["hit_rate"] = round(x["hit"] / (x["hit"] + x["miss"]), 4) if x["hit"] + x["miss"] else None
    d["cost"] = {"days": dict(sorted(by_day.items(), reverse=True))}
    return JSONResponse(d, headers={"Cache-Control": "no-store"})


async def admin_cost(request: Request):
    """花费记录：每条请求的 token 与钱（按官方价、高峰/空闲/法定节假日），以及按天汇总。"""
    if not _check_admin(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    try:
        days = int(request.query_params.get("days", "7"))
        limit = int(request.query_params.get("limit", "100"))
    except Exception:
        days, limit = 7, 100
    await cost.ensure_holidays(cost.datetime.now(cost.TZ).year)
    return JSONResponse(cost.read(max(1, min(days, 366)), max(1, min(limit, 2000))),
                        headers={"Cache-Control": "no-store"})


async def admin_recall_reindex(request: Request):
    if not _check_admin(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    full = request.query_params.get("full") == "1"
    asyncio.create_task(recall.build_index(full))
    return JSONResponse({"started": True, "full": full, **recall.status()})


# ---- 后台任务 ----

async def background_worker():
    if not config.AUTO_REFRESH:
        log.info("AUTO_REFRESH=0，后台自动刷新已关闭。请在 /console 手动触发。")
        return
    await asyncio.sleep(3)
    while True:
        try:
            if await memory.seed_from_ob_if_empty():
                log.info("已从 Ombre Brain 搬运初始长期记忆")
        except Exception:
            log.exception("OB 初始搬运失败（下次再试）")
        try:
            stats = await memory.refresh_once(0)
            log.info("记忆刷新完成: %s", stats)
        except Exception:
            log.exception("记忆刷新失败")
        await asyncio.sleep(max(600.0, config.REFRESH_HOURS * 3600.0))


_activity = {"last": 0.0, "quiet_done": 0.0}


async def quiet_worker():
    """她安静超过 1 小时，就补跑一次总结，保证睡前刚说的约定在她醒来前已经记上。"""
    if not config.AUTO_REFRESH:
        return
    while True:
        await asyncio.sleep(300)
        try:
            last = _activity["last"]
            if last and time.time() - last >= 3600 and _activity["quiet_done"] < last:
                _activity["quiet_done"] = time.time()
                stats = await memory.refresh_once(0)
                log.info("安静补总结完成: %s", stats)
        except Exception:
            log.exception("安静补总结失败")


async def admin_promises(request: Request):
    if not _check_admin(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    scope = request.query_params.get("close") or ""
    if scope:
        return JSONResponse({"ok": await promises.close(scope)})
    return JSONResponse({"promises": await promises.list_all()})


async def admin_study(request: Request):
    """宝宝学习进度：GET 读 {"text","updated_at"}；PUT {"text"} 整篇覆盖（下个窗口生效）。"""
    if not _check_admin(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    if request.method == "PUT":
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"ok": False, "error": "JSON 解析失败"}, status_code=400)
        text = body.get("text") if isinstance(body, dict) else None
        if not isinstance(text, str):
            return JSONResponse({"ok": False, "error": "请求体要有 text（字符串）"}, status_code=400)
        try:
            updated_at = await study.admin_put(text)
        except Exception as exc:
            log.exception("控制台保存学习进度失败")
            return JSONResponse({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status_code=500)
        log.info("控制台编辑学习进度（%d 字）", len(text.strip()))
        return JSONResponse({"ok": True, "text": text.strip(), "updated_at": updated_at})
    try:
        d = await study.get()
    except Exception as exc:
        return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=500)
    return JSONResponse({"text": d["text"], "updated_at": d["updated_at"]})


@contextlib.asynccontextmanager
async def lifespan(app):
    promises.load()
    study.load()
    worker_notes.load()
    task = asyncio.create_task(background_worker())
    qtask = asyncio.create_task(quiet_worker())
    ptask = asyncio.create_task(patrol.worker(_activity))
    rtask = asyncio.create_task(recall.index_worker())
    yield
    task.cancel()
    rtask.cancel()
    qtask.cancel()
    ptask.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    # 关闭共享连接池
    global _shared_client
    if _shared_client is not None and not _shared_client.is_closed:
        await _shared_client.aclose()
    _shared_client = None


async def console(_: Request):
    return FileResponse("console.html", media_type="text/html")


# ---- Hark 信箱 ----
async def admin_hark_say(request: Request):
    if not _check_admin(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    try:
        body = await request.json()
    except Exception:
        body = {}
    text = (body.get("text") or "").strip()
    if not text:
        return JSONResponse({"error": "text 为空"}, status_code=400)
    return JSONResponse({"ok": True, "item": hark_inbox.put(text)})


async def admin_hark_list(request: Request):
    if not _check_admin(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    return JSONResponse({"items": hark_inbox.all_items()})


async def hark_inbox_get(request: Request):
    if not _check_gateway(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    return JSONResponse({"items": hark_inbox.pending()})


async def hark_inbox_ack(request: Request):
    if not _check_gateway(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    try:
        body = await request.json()
    except Exception:
        body = {}
    ids = [str(x) for x in (body.get("ids") or [])]
    n = hark_inbox.ack(ids)
    if n:
        hark_diary.schedule_refresh()
    return JSONResponse({"ok": True, "acked": n})


async def admin_hark_diary(request: Request):
    if not _check_admin(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    if request.method == "POST" or request.query_params.get("refresh"):
        return JSONResponse(await hark_diary.refresh())
    return JSONResponse({"entries": hark_diary.all_entries(), "block": hark_diary.block_text()})


app = Starlette(routes=[
    Route("/", index, methods=["GET"]),
    Route("/admin/status", admin_status, methods=["GET"]),
    Route("/admin/hark_say", admin_hark_say, methods=["POST"]),
    Route("/admin/hark_list", admin_hark_list, methods=["GET"]),
    Route("/admin/hark_diary", admin_hark_diary, methods=["GET", "POST"]),
    Route("/hark/inbox", hark_inbox_get, methods=["GET"]),
    Route("/hark/inbox/ack", hark_inbox_ack, methods=["POST"]),
    Route("/console", console, methods=["GET"]),
    Route("/models", models_endpoint, methods=["GET"]),
    Route("/v1/models", models_endpoint, methods=["GET"]),
    Route("/chat/completions", chat_completions, methods=["POST"]),
    Route("/v1/chat/completions", chat_completions, methods=["POST"]),
    Route("/admin/memory", admin_memory, methods=["GET"]),
    Route("/admin/refresh", admin_refresh, methods=["GET", "POST"]),
    Route("/admin/restyle", admin_restyle, methods=["GET", "POST"]),
    Route("/admin/regenerate", admin_regenerate, methods=["GET", "POST"]),
    Route("/admin/profile_summarize", admin_profile_summarize, methods=["GET", "POST"]),
    Route("/admin/profile_status", admin_profile_status, methods=["GET"]),
    Route("/admin/import_ob", admin_import_ob, methods=["GET", "POST"]),
    Route("/admin/import_core_rules", admin_import_core_rules, methods=["GET", "POST"]),
    Route("/admin/milestones/scan", admin_milestones_scan, methods=["GET", "POST"]),
    Route("/admin/milestones/delete", admin_milestones_delete, methods=["GET", "POST"]),
    Route("/admin/thread_close", admin_thread_close, methods=["GET", "POST"]),
    Route("/admin/memory_edit", admin_memory_edit, methods=["POST"]),
    Route("/admin/preview", admin_preview, methods=["GET"]),
    Route("/debug/xray", debug_xray, methods=["GET"]),
    Route("/admin/recall_log", admin_recall_log, methods=["GET"]),
    Route("/admin/promises", admin_promises, methods=["GET", "POST"]),
    Route("/admin/study", admin_study, methods=["GET", "PUT"]),
    Route("/admin/cost", admin_cost, methods=["GET"]),
    Route("/admin/work", admin_work, methods=["GET"]),
    Route("/admin/recall_test", admin_recall_test, methods=["GET"]),
    Route("/admin/recall_reindex", admin_recall_reindex, methods=["GET", "POST"]),
], lifespan=lifespan)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port, access_log=False, timeout_keep_alive=120)
