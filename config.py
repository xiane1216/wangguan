"""记忆网关配置：所有参数都从环境变量读取（Zeabur 的 Variables 里配置）。"""
import os


def _int(name: str, default: int) -> int:
    try:
        return int((os.environ.get(name, "") or "").strip() or default)
    except Exception:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float((os.environ.get(name, "") or "").strip() or default)
    except Exception:
        return default


# ---- DeepSeek（对话透传 + 记忆总结共用一个 Key） ----
# 官方 API 模型名：deepseek-flash（就是 DeepSeek-V4.1-Flash，注意不是 deepseek-v4.1-flash）
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "").strip()
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip().rstrip("/")
SUMMARY_MODEL = os.environ.get("SUMMARY_MODEL", "deepseek-flash").strip()
SUMMARY_TEMPERATURE = _float("SUMMARY_TEMPERATURE", 0.2)
SUMMARY_MAX_TOKENS = _int("SUMMARY_MAX_TOKENS", 24000)  # flash推理烧16K+是常态（实测满一天的记录能把16K全烧光），不给够正文出不来

# ---- Supabase（读聊天记录 chat_messages + 存网关自己的记忆表 gateway_memory） ----
# 注意：网关部署在海外，这里填 Supabase 的"原始"项目地址（xxx.supabase.co），不要填中转域名
SUPABASE_URL = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "").strip()
CHAT_TABLE = os.environ.get("CHAT_TABLE", "chat_messages")
MEMORY_TABLE = os.environ.get("MEMORY_TABLE", "gateway_memory")
ASSISTANT_ID = os.environ.get("ASSISTANT_ID", "").strip()  # 可选：只处理某个助手的记录，留空=全部

# ---- Ombre Brain（只在长期记忆为空时，把浮现记忆"原样"搬进来，之后网关自理） ----
OB_MCP_URL = os.environ.get("OB_MCP_URL", "").strip()
OB_MCP_TOKEN = os.environ.get("OB_MCP_TOKEN", "").strip()  # OB 开 token 鉴权后填同一个值；为空则不带凭证（兼容旧部署）

# ---- 鉴权 ----
GATEWAY_KEY = os.environ.get("GATEWAY_KEY", "").strip()    # App 供应商里填的 API Key
ADMIN_SECRET = os.environ.get("ADMIN_SECRET", "").strip()  # 管理接口的钥匙

# ---- 行为参数 ----
RECENT_DAYS = _int("RECENT_DAYS", 3)                     # "近期记忆"保留最近几天
REFRESH_HOURS = _float("REFRESH_HOURS", 2.0)             # 自动总结刷新周期（小时）
LAST_WINDOW_MESSAGES = _int("LAST_WINDOW_MESSAGES", 20)  # "上个窗口原始聊天记录"条数
MAX_BACKFILL_DAYS = _int("MAX_BACKFILL_DAYS", 30)        # 首次部署最多往回总结多少天历史
LONGTERM_MAX_CHARS = _int("LONGTERM_MAX_CHARS", 2000)    # 长期记忆全文上限（字）
RETIRE_LONGTERM = os.environ.get("RETIRE_LONGTERM", "0") == "1"  # 退役长期记忆：注入时跳过、刷新时不再合并（库里的数据原样保留）
TIMEZONE = os.environ.get("TIMEZONE", "Asia/Shanghai")
USER_LABEL = os.environ.get("USER_LABEL", "宝宝")  # 记忆里对用户的称呼
AI_LABEL = os.environ.get("AI_LABEL", "我")          # 记录里 AI 的自称（第一人称）
UPSTREAM_READ_TIMEOUT = _int("UPSTREAM_READ_TIMEOUT", 300)  # 上游长回复读超时（秒）
WINDOW_TTL_HOURS = _float("WINDOW_TTL_HOURS", 2.0)       # 空闲窗口多久后允许重建（活跃窗口永不重建）
# 注意：必须明显大于 App 心跳间隔。心跳是闲置期间唯一给窗口续命的请求，
# 60 分钟心跳 + 1 小时过期线 = 每次心跳都刚好过期几秒 → 每次都重拼块 → 缓存全灭。
AUTO_REFRESH = os.environ.get("AUTO_REFRESH", "0") == "1"  # 是否启用后台自动刷新（默认关闭，用 UI 手动触发）
PATROL_MINUTES = _float("PATROL_MINUTES", 30)  # 约定巡查间隔（分钟）：聊天中途新说的约定不等日总结；0=关闭

# ---- bugfix 新增参数 ----
ROUGH_MAX_TOKENS = _int("ROUGH_MAX_TOKENS", 8000)          # 粗略归档 max_tokens（原 1200 会被推理烧光导致空正文）
NEW_WINDOW_REDETECT_SECONDS = _float("NEW_WINDOW_REDETECT_SECONDS", 300)  # 缓存命中但 0 条 assistant 回复且超过此秒数 → 视为同开场白新窗，强制重建
CUR_WINDOW_MAX_AGE_HOURS = _float("CUR_WINDOW_MAX_AGE_HOURS", 6.0)        # 定位"当前窗口"时只看最近 N 小时的 user 消息（防陈年问候语误匹配）

# ---- 窗口内滚动压缩（治"越聊越卡"） ----
ROLLING_TRIGGER = _int("ROLLING_TRIGGER", 120)         # 约50轮压一次；user/assistant 消息超过多少条开始压缩（0=关闭滚动压缩）
ROLLING_KEEP = _int("ROLLING_KEEP", 20)                # 压缩后保留最近多少条原文
ROLLING_BATCH_MAX = _int("ROLLING_BATCH_MAX", 3000)      # 每次压 100 来条，新摘要最多多少字
ROLLING_SUMMARY_MAX = _int("ROLLING_SUMMARY_MAX", 20000)    # 滚动摘要超过多少字就在压缩那轮再压一遍
ROLLUP_MAX_TOKENS = _int("ROLLUP_MAX_TOKENS", 8000)    # 单次滚动摘要输出上限

# ---- 记忆分层（日/月/季/年）字数与 token 上限 ----
DAILY_MAX_CHARS = _int("DAILY_MAX_CHARS", 2500)        # 每日概括字数上限（软约束，写进提示词）
DAILY_MAX_TOKENS = _int("DAILY_MAX_TOKENS", 8000)      # 每日概括输出 token 上限（思考已禁用=纯正文，给足余量；截断有重试兜底）
MONTHLY_MAX_CHARS = _int("MONTHLY_MAX_CHARS", 2000)    # 每月概览字数上限
MONTHLY_MAX_TOKENS = _int("MONTHLY_MAX_TOKENS", 3500)  # 每月概览输出 token 上限
QUARTERLY_MAX_CHARS = _int("QUARTERLY_MAX_CHARS", 2500) # 每季概览字数上限
QUARTERLY_MAX_TOKENS = _int("QUARTERLY_MAX_TOKENS", 4000) # 每季概览输出 token 上限
YEARLY_MAX_CHARS = _int("YEARLY_MAX_CHARS", 3000)      # 每年概览字数上限
YEARLY_MAX_TOKENS = _int("YEARLY_MAX_TOKENS", 5000)    # 每年概览输出 token 上限

# ---- 全天覆盖（治"总结不完：丢晚上/丢上午"） ----
DAILY_RAW_MESSAGES = _int("DAILY_RAW_MESSAGES", 1500)  # 每日总结直接读最近多少条原文；更早的先压成"较早时段要点"
HEAD_MAX_CHARS = _int("HEAD_MAX_CHARS", 3000)          # "较早时段要点"字数上限
HEAD_MAX_TOKENS = _int("HEAD_MAX_TOKENS", 3000)        # "较早时段要点"输出 token 上限

# ---- 分层注入条数（近细远粗，更早的留在库里不注入） ----
RECENT_MONTHS = _int("RECENT_MONTHS", 2)               # 注入保留最近几个月概览
RECENT_QUARTERS = _int("RECENT_QUARTERS", 1)           # 注入保留最近几个季概览
RECENT_YEARS = _int("RECENT_YEARS", 1)                 # 注入保留最近几年概览

# ---- 我和宝宝的大事（里程碑记忆，kind=milestone） ----
MILESTONE_MAX_TOKENS = _int("MILESTONE_MAX_TOKENS", 8000)      # 大事识别输出 token 上限（全量最多 50 条）
MILESTONE_MAX_CHARS = _int("MILESTONE_MAX_CHARS", 160)         # 单条大事字数上限
MILESTONE_SOFT_LIMIT = _int("MILESTONE_SOFT_LIMIT", 50)        # 软上限：超过后在结果里警告（不阻止写入）

# ---- 还没完的事（开放线索，kind=thread） ----
# 每日总结顺带登记"悬而未决、值得过几天跟进"的事；注入时列给模型，让他会主动惦记、追问。
THREAD_MAX_AGE_DAYS = _int("THREAD_MAX_AGE_DAYS", 14)          # 开放超过 N 天没有推进的自动休眠（不再注入，记录保留）
THREAD_REVIEW_INTERVAL_DAYS = _int("THREAD_REVIEW_INTERVAL_DAYS", 7)  # 每周反刍：对照最近一周总结，批量补漏判定
THREAD_MAX_INJECT = _int("THREAD_MAX_INJECT", 10)              # 注入块最多列几条（按更新时间旧的先挤掉）

# ---- 宝宝画像（手动触发的用户画像记忆，kind=profile） ----
PROFILE_MAX_CHARS = _int("PROFILE_MAX_CHARS", 1200)        # 画像全文上限（字）
PROFILE_BATCH_MESSAGES = _int("PROFILE_BATCH_MESSAGES", 200)  # 提取层每批处理多少条消息
PROFILE_CONCURRENCY = _int("PROFILE_CONCURRENCY", 3)       # 提取层并发路数（官方 flash 并发上限 2500，这点并发毫无压力）
PROFILE_EXTRACT_MAX_TOKENS = _int("PROFILE_EXTRACT_MAX_TOKENS", 4000)  # 提取层单批输出 token 上限
PROFILE_COMPOSE_MAX_TOKENS = _int("PROFILE_COMPOSE_MAX_TOKENS", 4000)  # 成稿层输出 token 上限


# ---- 宝宝学习进度（kind=study，study.py） ----
STUDY_ENABLED = os.environ.get("STUDY_ENABLED", "1") == "1"        # 总开关：注入 + 日总结里更新 + 睡醒提示
STUDY_PROMPT = os.environ.get("STUDY_PROMPT", "").strip()           # 重写提示词，留空用 study.py 里的默认（原样）
STUDY_MAX_TOKENS = _int("STUDY_MAX_TOKENS", 1500)                   # 重写输出上限（400 字正文，思考已关）
STUDY_WAKE_HINT = os.environ.get("STUDY_WAKE_HINT", "1") == "1"    # 睡醒第一句贴「帮她定今天计划」
STUDY_WAKE_GAP_HOURS = _float("STUDY_WAKE_GAP_HOURS", 5)            # 隔多久算睡醒（同约定的 WAKE_GAP_HOURS）
STUDY_WAKE_FROM = _int("STUDY_WAKE_FROM", 5)                        # 只在这个钟点区间内提示（北京时间，含）
STUDY_WAKE_TO = _int("STUDY_WAKE_TO", 14)                           # 到这个钟点为止（不含）

def supabase_ready() -> bool:
    return bool(SUPABASE_URL and SUPABASE_KEY)


def deepseek_ready() -> bool:
    return bool(DEEPSEEK_API_KEY)


# ---- 向量召回（recall.py） ----
RECALL_ENABLED = os.environ.get("RECALL_ENABLED", "1") == "1"
SILICONFLOW_API_KEY = os.environ.get("SILICONFLOW_API_KEY", "").strip()
SILICONFLOW_BASE_URL = os.environ.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1").strip().rstrip("/")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-m3").strip()
RERANK_MODEL = os.environ.get("RERANK_MODEL", "BAAI/bge-reranker-v2-m3").strip()
RECALL_DATA_DIR = os.environ.get("RECALL_DATA_DIR", "/app/data").strip()
RECALL_MIN_SCORE = _float("RECALL_MIN_SCORE", 0.15)        # 重排分数门槛，过了才贴
RECALL_MAX_HITS = _int("RECALL_MAX_HITS", 3)              # 最多贴几段
RECALL_MAX_CHARS = _int("RECALL_MAX_CHARS", 600)          # 贴的总字数上限
RECALL_TOPK = _int("RECALL_TOPK", 20)                     # 向量粗筛候选数
RECALL_EXCLUDE_DAYS = _float("RECALL_EXCLUDE_DAYS", 3)    # 最近几天的不召回（已在近期记忆里）
RECALL_MIN_QUERY_CHARS = _int("RECALL_MIN_QUERY_CHARS", 5) # 去掉称呼语气词后少于几个字就跳过
RECALL_MIN_CHUNK_CHARS = _int("RECALL_MIN_CHUNK_CHARS", 4) # 她那段话少于几个字不进索引
RECALL_TIMEOUT = _float("RECALL_TIMEOUT", 3.0)            # 单次向量/重排接口超时（秒），超时就不贴
RECALL_INDEX_MINUTES = _float("RECALL_INDEX_MINUTES", 30) # 多久增量建一次索引
RECALL_KW_TOPK = _int("RECALL_KW_TOPK", 10)              # 关键词兜底最多补几个候选
RECALL_MIN_DOC_CHARS = _int("RECALL_MIN_DOC_CHARS", 8)    # 旧片段里她的话去掉语气词后少于几个字不召回（过滤"你猜我在干嘛"这类）
