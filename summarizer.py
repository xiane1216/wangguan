"""DeepSeek 总结器。

模型：deepseek-flash（DeepSeek-V4.1-Flash 的官方 API 名）。
所有总结都带防幻觉铁律：只概括真实聊过、原文明确出现的内容，禁止编造。

记忆分层：
- 详细每日（最近3天用）：summarize_day
- 粗略归档（老日子用，一天一两句话）：rough_from_raw / rough_from_summary
- 月度概览：summarize_month / merge_month_in_progress
- 季度概览：summarize_quarter
- 年度概览：summarize_year
- 长期记忆合并（旧逻辑兜底）：merge_longterm
- 窗口内滚动摘要（治越聊越卡）：summarize_rollup
"""
import asyncio
import logging
import re

import httpx

import config
import prompts

log = logging.getLogger(__name__)

# 思考标签的 unicode 转义写法（防止个别模型把标签混进正文）
_THINK_OPEN = "\u003c\u0074\u0068\u0069\u006e\u006b\u003e"
_THINK_CLOSE = "\u003c\u002f\u0074\u0068\u0069\u006e\u006b\u003e"

# 正文起始标记：prompt 要求模型输出第一行必须是它。
# 只取「最后一次出现」之后的内容，标记之前的推理/复述/废话一律丢弃。
_MARKER = "「记忆归档开始」"
# 宽松匹配：模型经常不带「」输出（裸文字/【】/其他引号），严格匹配剥不掉标记，
# 结果脏头部存进记忆、rough 的 [N] 重要度前缀不在字符串开头导致打分全部失效。
_MARKER_RE = re.compile(r"[「【『\"'“”]*记忆归档开始[」』】\"'“”]*\s*[:：]?\s*")


def _clean(text: str) -> str:
    text = str(text or "")
    # 1) 去掉成对思考标签及其中内容
    text = re.sub(re.escape(_THINK_OPEN) + r".*?" + re.escape(_THINK_CLOSE), "", text, flags=re.S)
    # 2) 去掉落单的思考标签
    text = text.replace(_THINK_OPEN, "").replace(_THINK_CLOSE, "")
    # 3) 截取正文起始标记之后的内容（防推理泄漏），标记写法宽松匹配
    matches = list(_MARKER_RE.finditer(text))
    if matches:
        text = text[matches[-1].end():]
    return text.strip()


async def _chat(messages: list, max_tokens: int, temperature: float, strict_full: bool = False,
                kind: str = "后台总结") -> str:
    if not config.deepseek_ready():
        raise RuntimeError("DEEPSEEK_API_KEY 未配置")
    payload = {
        "model": config.SUMMARY_MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        # 关闭思考模式：deepseek-flash 默认 high 强度推理，会把 max_tokens 烧光导致无正文
        "thinking": {"type": "disabled"},
    }
    input_chars = sum(len(str(m.get("content") or "")) for m in messages)
    data = {}
    async with httpx.AsyncClient(timeout=httpx.Timeout(connect=20, read=180, write=20, pool=20)) as client:
        for attempt in range(3):
            r = await client.post(
                f"{config.DEEPSEEK_BASE_URL}/chat/completions",
                headers={
                    "Authorization": f"Bearer {config.DEEPSEEK_API_KEY}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            if r.status_code == 429 and attempt < 2:
                await asyncio.sleep(30)  # 限流：等半分钟重试
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"DeepSeek HTTP {r.status_code}: {r.text[:300]}")
            try:
                data = r.json()
            except Exception:
                raise RuntimeError(f"DeepSeek 返回了无法解析的响应: {r.text[:200]}")
            if data.get("error"):
                # 上游故障时可能出现 200 + {"error": ...} 结构
                raise RuntimeError(f"DeepSeek 返回错误: {str(data['error'])[:300]}")
            try:
                import cost
                cost.record(str(payload.get("model") or ""), data.get("usage") or {}, kind)
            except Exception:
                pass
            message = ((data.get("choices") or [{}])[0]).get("message") or {}
            content = str(message.get("content") or "").strip()
            if content:
                if strict_full:
                    usage = data.get("usage") or {}
                    finish = ((data.get("choices") or [{}])[0]).get("finish_reason") or ""
                    if finish == "length":
                        # 输出顶到 max_tokens 被截断——总结按时间顺序写，被砍的正是"晚上"，
                        # 绝不能当正常结果存库，必须让调用方重试。
                        raise RuntimeError(f"输出达到max_tokens上限被截断（completion_tokens={usage.get('completion_tokens')}）")
                return _clean(content)
            # 空壳响应：finish/usage/token 统计全没有——上游服务故障/过载的典型症状，稍等重试
            log.warning("DeepSeek 返回空响应（第 %d/3 次，输入 %d 字）", attempt + 1, input_chars)
            if attempt < 2:
                await asyncio.sleep(5)
    # 铁律：reasoning_content 是思考过程，不是答案，绝不能存成记忆——宁报错不硬存。
    choice = (data.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    usage = data.get("usage") or {}
    rc = str(message.get("reasoning_content") or "")
    raise RuntimeError(
        f"DeepSeek 连续3次返回空正文（finish={choice.get('finish_reason')} "
        f"completion_tokens={usage.get('completion_tokens')} reasoning_chars={len(rc)} 输入{input_chars}字）"
        f"——上游服务故障或过载，稍后重试即可。原始响应片段: {str(data)[:150]}"
    )


def _clip(s, n: int) -> str:
    # 带图/表情包的消息 content 是列表（多段），只取文字段，图片记作［图片］
    if isinstance(s, list):
        parts = []
        for p in s:
            if isinstance(p, dict):
                if p.get("type") == "text":
                    parts.append(str(p.get("text") or ""))
                elif p.get("type") in ("image_url", "image", "input_image"):
                    parts.append("［图片］")
            elif isinstance(p, str):
                parts.append(p)
        s = " ".join(x for x in parts if x)
    elif not isinstance(s, str):
        s = str(s or "")
    s = (s or "").strip()
    return s if len(s) <= n else s[:n] + "…(过长已截断)"


def _hard_cap(text: str, max_chars: int) -> str:
    """硬截断：最终字数绝不超过 max_chars（在段落边界截，尽量不砍半句）。"""
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    # 尽量回退到最近的换行，避免把一句话砍成两半
    idx = cut.rfind("\n")
    if idx > max_chars * 0.6:
        cut = cut[:idx]
    return cut


def transcript(rows: list, max_messages: int = 400, clip: int = 2000, stamps=None) -> str:
    """把聊天记录转成「[时间] 角色: 内容」纯文本（原文摘录用，零加工）。

    注意：rows 按时间升序。日总结要覆盖全天，必须取"最近 max_messages 条"（rows[-max_messages:]），
    不能取 rows[:max_messages]（那样会把最新的消息丢掉）。"""
    picked = rows[-max_messages:] if len(rows) > max_messages else rows
    off = len(rows) - len(picked)
    out = []
    for idx, r in enumerate(picked):
        role = r.get("role")
        if role not in ("user", "assistant"):
            continue
        who = config.USER_LABEL if role == "user" else config.AI_LABEL
        ts = str(r.get("created_at") or "").replace("T", " ")
        hm = ts[11:16] if len(ts) >= 16 else ""
        if stamps is not None:
            hm = stamps.get(idx + off, "")  # 滚动摘要：用网关记录的「月-日 时:分」
        prefix = f"[{hm}] " if hm else ""
        out.append(f"{prefix}{who}: {_clip(r.get('content'), clip)}")
    return "\n".join(out)


_RETRY_SUFFIX = ("\n\n注意：你上一次的输出超过长度上限被截断了。这次必须更狠地压缩："
                "每个话题最多一两句、次要内容半句带过，但全天每个聊过的时段都必须保留，"
                "务必写到当天最后一条消息所在的时段（含深夜）。")


async def _head_notes(date_str: str, rows: list) -> str:
    """一天消息太多时，把"更早时段"先压成要点（治"只总结尾巴、丢上午"）。失败返回空串，退化为旧行为。"""
    text = transcript(rows, max_messages=2500, clip=400)
    if not text.strip():
        return ""
    prompt = prompts.DAY_HEAD.format(user_label=config.USER_LABEL, date=date_str, transcript=text)
    try:
        head = await _chat(
            [{"role": "user", "content": prompt}],
            config.HEAD_MAX_TOKENS,
            config.SUMMARY_TEMPERATURE,
        )
    except Exception:
        log.exception("较早时段要点生成失败（本次将只总结较晚时段）")
        return ""
    return _hard_cap(head, config.HEAD_MAX_CHARS)


async def _day_material(date_str: str, rows: list, clip: int) -> str:
    """把一整天的记录组装成总结素材：消息不超过 DAILY_RAW_MESSAGES 条时直接全量；
    超过时把更早的先压成"较早时段要点"拼在开头，保证全天覆盖。"""
    n = config.DAILY_RAW_MESSAGES
    if len(rows) <= n:
        return transcript(rows, max_messages=n, clip=clip)
    head = await _head_notes(date_str, rows[:-n])
    body = transcript(rows[-n:], max_messages=n, clip=clip)
    if not head.strip():
        return body
    return ("【当天较早时段聊天要点（已压缩，非原文）】\n" + head.strip()
            + "\n\n【当天较晚时段聊天原文】\n" + body)


# ---- 开放线索（"还没完的事"） ----

_RE_THREAD_CLOSE = re.compile(r"^\[闭环\]\s*T(\d+)\s*$")
_RE_THREAD_OPEN = re.compile(r"^\[线索\]\s*(.+)$")
_RE_PROMISE_DONE = re.compile(r"^\[兑现\]\s*P(\d+)\s*$")
_RE_PROMISE_OPEN = re.compile(r"^\[约定\]\s*(.+)$")


def split_daily_threads(text: str) -> tuple[str, dict]:
    """把每日总结输出里的 [线索]/[闭环] 附加行抽出来，返回 (纯正文, 线索操作)。

    这两类行是给记忆系统的信号，不能混进正文存库。正文里被模型误写在行中间的
    不算（只认独立成行），宁漏勿错。"""
    closed: list[str] = []
    opened: list[str] = []
    body: list[str] = []
    p_open: list[list[str]] = []
    p_done: list[str] = []
    for raw in (text or "").strip().splitlines():
        line = raw.strip()
        m = _RE_PROMISE_DONE.match(line)
        if m:
            p_done.append("P" + m.group(1))
            continue
        m = _RE_PROMISE_OPEN.match(line)
        if m:
            parts = re.split(r"\s*[｜|]\s*", m.group(1).strip(), maxsplit=1)
            desc = parts[0].strip()
            when = parts[1].strip() if len(parts) > 1 else "无"
            if desc:
                p_open.append([desc[:80], when[:40]])
            continue
        m = _RE_THREAD_CLOSE.match(line)
        if m:
            closed.append("T" + m.group(1))
            continue
        m = _RE_THREAD_OPEN.match(line)
        if m:
            desc = m.group(1).strip()
            if desc:
                opened.append(desc[:60])
            continue
        body.append(raw)
    return "\n".join(body).strip(), {"opened": opened, "closed": closed,
                                      "p_open": p_open, "p_done": p_done}


async def summarize_day(date_str: str, rows: list, open_threads: str = "",
                        open_promises: str = "") -> tuple[str, dict]:
    """详细每日概括（最近3天用）。覆盖全天，别漏掉最晚时段。

    治"总结不完"三道保险：
    1. 超量天拼"较早时段要点"，不再只看最后N条丢上午；
    2. 输出顶到 max_tokens（strict_full）会被拦下，附言重试一次"压缩更狠但覆盖全天"；
    3. 模型写超字数上限时，单独做一轮"只减细节不减时段"的压缩，硬截断只做最后兜底。

    open_threads：当前未闭环线索清单（编号文本）。模型顺带输出 [线索]/[闭环] 附加行，
    一次调用两用，不多花调用。返回 (正文, 线索操作)，正文已剥离附加行，
    线索操作 = {"opened": [描述...], "closed": ["T2"...]} 由 memory 层写 thread 表。
    """
    text = await _day_material(date_str, rows, clip=800)
    if not text.strip():
        return "", {"opened": [], "closed": [], "p_open": [], "p_done": []}
    base_prompt = prompts.DAILY_SUMMARY.format(
        user_label=config.USER_LABEL,
        ai_label=config.AI_LABEL,
        date=date_str,
        max_chars=config.DAILY_MAX_CHARS,
        transcript=text,
        open_threads=(open_threads or "").strip() or "无",
        open_promises=(open_promises or "").strip() or "无",
    )
    summary = ""
    try:
        summary = await _chat(
            [{"role": "user", "content": base_prompt}],
            config.DAILY_MAX_TOKENS,
            config.SUMMARY_TEMPERATURE,
            strict_full=True,
        )
    except RuntimeError as exc:
        if "被截断" not in str(exc):
            raise  # 其他错误（空正文/HTTP）照常上抛，让按天循环记录失败
        log.warning("每日概括输出被截断，压缩后重试一次：%s", date_str)
        summary = await _chat(
            [{"role": "user", "content": base_prompt + _RETRY_SUFFIX}],
            config.DAILY_MAX_TOKENS,
            config.SUMMARY_TEMPERATURE,
            strict_full=True,
        )
    # 剥离 [线索]/[闭环] 附加行 + 首行「记忆归档开始」标记，后续压缩只作用正文
    body, thread_ops = split_daily_threads(_clean(summary))
    if len(body) > config.DAILY_MAX_CHARS:
        # 超长但完整：做一轮"减细节不减时段"的压缩，避免硬截断砍掉晚上
        try:
            compact = await _chat(
                [{"role": "user", "content": prompts.DAILY_COMPRESS.format(
                    date=date_str,
                    max_chars=config.DAILY_MAX_CHARS,
                    summary=body,
                    user_label=config.USER_LABEL,
                )}],
                config.DAILY_MAX_TOKENS,
                config.SUMMARY_TEMPERATURE,
                strict_full=True,
            )
            if compact.strip():
                body = split_daily_threads(compact)[0]
        except Exception:
            log.exception("超长总结压缩失败：%s（退化为硬截断）", date_str)
    if len(body) > config.DAILY_MAX_CHARS:
        log.warning("每日概括最终超长，硬截断兜底：%s（%d 字）", date_str, len(body))
    return _hard_cap(body, config.DAILY_MAX_CHARS), thread_ops


_RE_THREAD_REVIEW = re.compile(r"^\[(了结|悬|更新)\]\s*(.*)$")


async def review_threads(threads_text: str, recent_text: str) -> list[dict]:
    """每周反刍：拿最近一周的聊天概括对照所有未闭环线索，批量补漏判定。

    每日总结里的实时闭环会有漏判，这里是第二道网。返回
    [{"id": "T3", "action": "resolved"|"keep"|"update", "desc": str}]，
    解析不到的行直接忽略，宁漏勿错。"""
    prompt = prompts.THREAD_REVIEW.format(
        user_label=config.USER_LABEL,
        ai_label=config.AI_LABEL,
        threads=threads_text,
        recent=recent_text,
    )
    raw = await _chat(
        [{"role": "user", "content": prompt}],
        2000,
        config.SUMMARY_TEMPERATURE,
    )
    ops: list[dict] = []
    for line in (raw or "").strip().splitlines():
        m = _RE_THREAD_REVIEW.match(line.strip())
        if not m:
            continue
        act, rest = m.group(1), m.group(2).strip()
        tid_m = re.match(r"T(\d+)", rest)
        if not tid_m:
            continue
        tid = "T" + tid_m.group(1)
        if act == "了结":
            ops.append({"id": tid, "action": "resolved", "desc": ""})
        elif act == "更新":
            desc = rest.split("|", 1)[1].strip() if "|" in rest else ""
            if desc:
                ops.append({"id": tid, "action": "update", "desc": desc[:60]})
        else:
            ops.append({"id": tid, "action": "keep", "desc": ""})
    return ops


def parse_importance(text: str) -> tuple[str, int]:
    """从粗略归档输出里剥掉 [N] 重要度前缀，返回 (纯文本, 重要度)。

    没有 [N] 前缀或 N 不在 1-5 范围时，按 3 分处理（中性默认值）。
    容忍残留的头部标记行（如"记忆归档开始"）：先跳过再解析，
    否则 [N] 不在字符串开头，打分会全部落到默认 3 分。
    """
    s = (text or "").strip()
    m = re.match(r"^[「【『\"'“”]*记忆归档开始[」』】\"'“”]*\s*[:：]?\s*\n?", s)
    if m:
        s = s[m.end():].strip()
    m = re.match(r"^\[?([1-5])\]?\s*[,，、:：]?\s*(.*)$", s, re.S)
    if m:
        return m.group(2).strip(), int(m.group(1))
    return s, 3


async def rough_from_raw(date_str: str, rows: list) -> tuple[str, int]:
    """从一天的原始聊天记录直接生成粗略归档（1~3 句话）。

    超量天同样拼"较早时段要点"——历史回填（比如补8月的粗归档）时，
    不能让月度概览只建立在"每天最后400条"的尾巴视角上。"""
    text = await _day_material(date_str, rows, clip=400)
    if not text.strip():
        return "", 3
    prompt = prompts.ROUGH_ARCHIVE.format(
        user_label=config.USER_LABEL,
        ai_label=config.AI_LABEL,
        date=date_str,
        transcript=text,
    )
    raw = await _chat(
        [{"role": "user", "content": prompt}],
        config.SUMMARY_MAX_TOKENS,
        config.SUMMARY_TEMPERATURE,
    )
    return parse_importance(_clean(raw))


async def rough_from_summary(date_str: str, daily_text: str) -> tuple[str, int]:
    """把已有的详细每日概括压缩成粗略归档（更省输入）。
    bugfix：max_tokens 从 1200 提到 ROUGH_MAX_TOKENS（默认 8000）——
    flash 推理烧 token 是常态，1200 会被推理烧光导致空正文抛错，正好触发归档失败。"""
    prompt = prompts.ROUGH_FROM_SUMMARY.format(
        date=date_str, daily=daily_text,
        user_label=config.USER_LABEL, ai_label=config.AI_LABEL)
    raw = await _chat(
        [{"role": "user", "content": prompt}],
        config.ROUGH_MAX_TOKENS,
        config.SUMMARY_TEMPERATURE,
    )
    return parse_importance(_clean(raw))


async def summarize_month(month_scope: str, texts: list) -> str:
    """把某月的每日/粗略记录压成月度概览（一次性，用于已结束的月）。"""
    joined = "\n".join(t for t in texts if (t or "").strip())
    if not joined.strip():
        return ""
    prompt = prompts.MONTHLY_SUMMARY.format(
        user_label=config.USER_LABEL,
        ai_label=config.AI_LABEL,
        scope=month_scope,
        max_chars=config.MONTHLY_MAX_CHARS,
        transcript=joined,
    )
    result = await _chat(
        [{"role": "user", "content": prompt}],
        config.MONTHLY_MAX_TOKENS,
        config.SUMMARY_TEMPERATURE,
    )
    return _hard_cap(result, config.MONTHLY_MAX_CHARS)


async def merge_month_in_progress(month_scope: str, existing: str, new_texts: list) -> str:
    """把新增的每日/粗略记录增量合并进「进行中」的月度概览。"""
    joined = "\n".join(t for t in new_texts if (t or "").strip())
    if not joined.strip():
        return (existing or "").strip()
    prompt = prompts.MONTHLY_IN_PROGRESS.format(
        user_label=config.USER_LABEL,
        ai_label=config.AI_LABEL,
        scope=month_scope,
        max_chars=config.MONTHLY_MAX_CHARS,
        existing=(existing or "").strip() or "（暂无）",
        new_texts=joined,
    )
    result = await _chat(
        [{"role": "user", "content": prompt}],
        config.MONTHLY_MAX_TOKENS,
        config.SUMMARY_TEMPERATURE,
    )
    return _hard_cap(result, config.MONTHLY_MAX_CHARS)


async def summarize_quarter(quarter_scope: str, texts: list) -> str:
    """把某季的月度概览压成季度概览。"""
    joined = "\n".join(t for t in texts if (t or "").strip())
    if not joined.strip():
        return ""
    prompt = prompts.QUARTERLY_SUMMARY.format(
        user_label=config.USER_LABEL,
        scope=quarter_scope,
        max_chars=config.QUARTERLY_MAX_CHARS,
        transcript=joined,
    )
    result = await _chat(
        [{"role": "user", "content": prompt}],
        config.QUARTERLY_MAX_TOKENS,
        config.SUMMARY_TEMPERATURE,
    )
    return _hard_cap(result, config.QUARTERLY_MAX_CHARS)


async def summarize_year(year_scope: str, texts: list) -> str:
    """把某年的季度概览压成年度概览。"""
    joined = "\n".join(t for t in texts if (t or "").strip())
    if not joined.strip():
        return ""
    prompt = prompts.YEARLY_SUMMARY.format(
        user_label=config.USER_LABEL,
        scope=year_scope,
        max_chars=config.YEARLY_MAX_CHARS,
        transcript=joined,
    )
    result = await _chat(
        [{"role": "user", "content": prompt}],
        config.YEARLY_MAX_TOKENS,
        config.SUMMARY_TEMPERATURE,
    )
    return _hard_cap(result, config.YEARLY_MAX_CHARS)


async def restyle_longterm(text: str) -> str:
    """把旧格式（第三人称/"用户"称呼）的长期记忆改写为第一人称，内容不变。"""
    if not (text or "").strip():
        return ""
    prompt = prompts.RESTYLE.format(longterm=text.strip(), user_label=config.USER_LABEL)
    return await _chat(
        [{"role": "user", "content": prompt}],
        config.SUMMARY_MAX_TOKENS,
        config.SUMMARY_TEMPERATURE,
    )


async def merge_longterm(existing: str, rough_texts: list) -> str:
    """把粗略归档合并进长期记忆（大概级别，全文 800 字内）。"""
    prompt = prompts.LONGTERM_MERGE.format(
        longterm=(existing or "").strip() or "（暂无）",
        roughs="\n".join(rough_texts),
        max_chars=config.LONGTERM_MAX_CHARS,
        user_label=config.USER_LABEL,
    )
    return await _chat(
        [{"role": "user", "content": prompt}],
        config.SUMMARY_MAX_TOKENS + 1500,  # 输出2000字(约1400token)的余量
        config.SUMMARY_TEMPERATURE,
    )


async def summarize_rollup(rows: list, stamps=None) -> str:
    """把窗口内被裁掉的早期消息压成滚动摘要（第一人称，防幻觉）。"""
    text = transcript(rows, max_messages=200, clip=800, stamps=stamps or {})
    if not text.strip():
        return ""
    prompt = prompts.ROLLUP.format(
        user_label=config.USER_LABEL,
        ai_label=config.AI_LABEL,
        transcript=text,
        max_chars=config.ROLLING_BATCH_MAX,
    )
    return await _chat(
        [{"role": "user", "content": prompt}],
        config.ROLLUP_MAX_TOKENS,
        config.SUMMARY_TEMPERATURE,
    )


async def shrink_rollup(summary: str) -> str:
    """滚动摘要太长时再压一遍（只用摘要里已有内容）。"""
    if not (summary or "").strip():
        return ""
    prompt = prompts.ROLLUP_SHRINK.format(user_label=config.USER_LABEL, summary=summary.strip(),
                                          max_chars=config.ROLLING_SUMMARY_MAX // 2)
    return await _chat(
        [{"role": "user", "content": prompt}],
        config.ROLLUP_MAX_TOKENS,
        config.SUMMARY_TEMPERATURE,
    )


# ---- 我和宝宝的大事（里程碑识别） ----

_MS_LINE = re.compile(r"^〔(\d{4}-\d{2}-\d{2})〕\s*(.*)$")


def _parse_ms_line(line: str):
    m = _MS_LINE.match(line.strip())
    if not m:
        return None
    content = m.group(2).strip()
    return (m.group(1), content) if content else None


def parse_milestone_items(text: str) -> list:
    """解析全量识别输出：〔YYYY-MM-DD〕内容 每行一条。"""
    out, seen = [], set()
    for line in str(text or "").splitlines():
        item = _parse_ms_line(line)
        if not item:
            continue
        if item in seen:  # 逐字重复行去重
            continue
        seen.add(item)
        out.append(item)
    return out


def parse_milestone_delta(text: str) -> dict:
    """解析增量识别输出：【新增】/【更新】两个区块，各含若干〔日期〕行。
    返回 {"new": [(date, text)], "updates": [(date, text)]}。"""
    new, updates, bucket = [], [], None
    for line in str(text or "").splitlines():
        s = line.strip()
        if s == "【新增】":
            bucket = new
            continue
        if s == "【更新】":
            bucket = updates
            continue
        if not s or s == "无":
            continue
        item = _parse_ms_line(s)
        if item and bucket is not None:
            bucket.append(item)
    return {"new": new, "updates": updates}


async def milestones_full(material: str) -> str:
    """全量识别：从全部归档材料里识别大事（覆盖重写用）。"""
    prompt = prompts.MILESTONE_FULL.format(
        user_label=config.USER_LABEL,
        ai_label=config.AI_LABEL,
        max_chars=config.MILESTONE_MAX_CHARS,
        material=material,
    )
    return await _chat(
        [{"role": "user", "content": prompt}],
        config.MILESTONE_MAX_TOKENS,
        config.SUMMARY_TEMPERATURE,
    )


async def milestones_incremental(existing_lines: list, new_texts: list) -> str:
    """增量识别：已有大事列表 + 新的每日记忆 → 判断有没有新大事/更新。"""
    prompt = prompts.MILESTONE_INCREMENTAL.format(
        user_label=config.USER_LABEL,
        ai_label=config.AI_LABEL,
        existing="\n".join(existing_lines) or "（还没有任何大事记录）",
        new_texts="\n".join(new_texts),
    )
    return await _chat(
        [{"role": "user", "content": prompt}],
        config.MILESTONE_MAX_TOKENS,
        config.SUMMARY_TEMPERATURE,
    )


# ---- 宝宝画像（两层隔离防编造：提取层见原文只出事实清单；成稿层只见清单不见原文） ----

_PROFILE_OPEN = "「画像开始」"
_PROFILE_CLOSE = "「画像结束」"
_EXTRACT_OPEN = "「提取开始」"


def _cut_between(text: str, open_marker: str, close_marker: str | None = None) -> str:
    """截取「开始标记之后、（若有）结束标记之前」的正文（防推理/废话泄漏）。"""
    text = str(text or "")
    idx = text.rfind(open_marker)
    if idx >= 0:
        text = text[idx + len(open_marker):]
    if close_marker:
        idx2 = text.rfind(close_marker)
        if idx2 >= 0:
            text = text[:idx2]
    return text.strip()


def _profile_transcript(rows: list, clip: int = 1500) -> str:
    """画像提取层专用转写：带 [月-日 时:分] 日期戳（提取的每条事实要标"依据日期"）。"""
    out = []
    for r in rows:
        role = r.get("role")
        if role not in ("user", "assistant"):
            continue
        who = config.USER_LABEL if role == "user" else config.AI_LABEL
        ts = str(r.get("created_at") or "").replace("T", " ")
        stamp = ts[5:16] if len(ts) >= 16 else ts  # "10-14 21:30"
        out.append(f"[{stamp}] {who}: {_clip(r.get("content"), clip)}")
    return "\n".join(out)


_EXTRACT_RETRY_SUFFIX = ("\n\n注意：你上一次的输出太长、超过上限被截断了。这次必须狠压："
                        "【事实】最多10条、【猜测】最多2条，每条连维度不超过40字，只挑最有价值的。"
                        "第一行仍必须输出「提取开始」")


async def extract_profile_facts(rows: list) -> str:
    """提取层：一批消息 → 关于用户的稳定事实清单。该批无可提取内容时返回空串。

    某批输出超长被截断时的降级链（一批超长绝不该让整个任务挂掉）：
    重试一次（要求更狠地压缩）→ 仍截断则放弃 strict，收下标记后的部分结果
    （截断只是少几条事实，行级去重 + 硬截断兜底，不会混进垃圾）。"""
    text = _profile_transcript(rows)
    if not text.strip():
        return ""
    prompt = prompts.PROFILE_EXTRACT.format(
        user_label=config.USER_LABEL,
        ai_label=config.AI_LABEL,
        transcript=text,
    )
    raw = ""
    try:
        raw = await _chat(
            [{"role": "user", "content": prompt}],
            config.PROFILE_EXTRACT_MAX_TOKENS,
            config.SUMMARY_TEMPERATURE,
            strict_full=True,  # 事实清单被 max_tokens 截断 = 断在一半，先拦下重试
        )
    except RuntimeError as exc:
        if "被截断" not in str(exc):
            raise
        log.warning("画像提取输出被截断，压缩后重试该批")
        try:
            raw = await _chat(
                [{"role": "user", "content": prompt + _EXTRACT_RETRY_SUFFIX}],
                config.PROFILE_EXTRACT_MAX_TOKENS,
                config.SUMMARY_TEMPERATURE,
                strict_full=True,
            )
        except RuntimeError as exc2:
            if "被截断" not in str(exc2):
                raise
            log.warning("画像提取重试仍截断，降级收下部分结果")
            raw = await _chat(
                [{"role": "user", "content": prompt + _EXTRACT_RETRY_SUFFIX}],
                config.PROFILE_EXTRACT_MAX_TOKENS,
                config.SUMMARY_TEMPERATURE,
            )
    facts = _cut_between(raw, _EXTRACT_OPEN)
    if not facts or facts.strip() == "无":
        return ""
    # 行级去重：模型复读/循环时同一行会重复出现
    seen, uniq = set(), []
    for line in facts.strip().splitlines():
        line = line.strip()
        if line and line != "无" and line not in seen:
            seen.add(line)
            uniq.append(line)
    return _hard_cap("\n".join(uniq), 2000)


_COMPOSE_RETRY_SUFFIX = ("\n\n注意：你上一次的输出超过长度上限被截断了。这次必须更精简："
                         "每节最多5条、每条不超过30字，没素材的小节直接跳过。"
                         "第一行仍必须是「画像开始」，最后一行「画像结束」。")


async def compose_profile(facts: str, existing_profile: str = "") -> str:
    """成稿层：事实清单（+已有旧画像）→ 画像全文。只见清单不见原文，无原料可编。

    输出超长同样降级：重试一次（更精简）→ 仍截断则收下「画像开始」后的部分
    （丢的是尾部小节，绝不因此让整个任务反复失败）。"""
    prompt = prompts.PROFILE_COMPOSE.format(
        user_label=config.USER_LABEL,
        ai_label=config.AI_LABEL,
        max_chars=config.PROFILE_MAX_CHARS,
        facts=facts.strip(),
        profile=(existing_profile or "").strip(),
    )
    raw = ""
    try:
        raw = await _chat(
            [{"role": "user", "content": prompt}],
            config.PROFILE_COMPOSE_MAX_TOKENS,
            config.SUMMARY_TEMPERATURE,
            strict_full=True,
        )
    except RuntimeError as exc:
        if "被截断" not in str(exc):
            raise
        log.warning("画像成稿输出被截断，精简后重试")
        try:
            raw = await _chat(
                [{"role": "user", "content": prompt + _COMPOSE_RETRY_SUFFIX}],
                config.PROFILE_COMPOSE_MAX_TOKENS,
                config.SUMMARY_TEMPERATURE,
                strict_full=True,
            )
        except RuntimeError as exc2:
            if "被截断" not in str(exc2):
                raise
            log.warning("画像成稿重试仍截断，降级收下部分画像")
            raw = await _chat(
                [{"role": "user", "content": prompt + _COMPOSE_RETRY_SUFFIX}],
                config.PROFILE_COMPOSE_MAX_TOKENS,
                config.SUMMARY_TEMPERATURE,
            )
    return _hard_cap(_cut_between(raw, _PROFILE_OPEN, _PROFILE_CLOSE), config.PROFILE_MAX_CHARS)
