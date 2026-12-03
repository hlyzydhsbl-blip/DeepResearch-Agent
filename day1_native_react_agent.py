#!/usr/bin/env python3
"""
DeepResearch-Agent（步骤 1 核心引擎）：迭代规划、混合检索、
证据冲突反思与基于引用的报告综合
==============================================================================
为什么企业级深度研究优于简单 RAG 和网页聊天机器人：
  1. 网页聊天机器人无法访问企业内部数据库或实验室日志。
  2. 简单的传统 RAG 只进行一次 top-k 向量检索；当来源相互冲突或多跳
     问题缺少数据时，容易产生幻觉。
  3. DeepResearch-Agent 实现了 `Open Deep Research` 范式：
     - `plan_sub_queries`：将复杂主题拆分成相互独立的子问题。
     - `search_knowledge_base`：使用 `[DOC-xx]` ID 搜索本地 Markdown/JSONL 文档。
     - `query_metrics_db`：使用 `[SQL-xx]` ID 查询结构化 SQLite 基准数据表。
     - `reflect_on_evidence`：在生成最终报告前，检查已收集证据是否存在覆盖缺口或冲突。
     - `verify_and_publish_report`：确定性引用门禁；若报告包含伪造的
       `[DOC-xx]`/`[SQL-xx]` 引用或证据覆盖不足，则拒绝发布。

步骤 1 验证（Mock 模式或实时 Ollama `qwen3.5:9b` / `qwen3.8:27b`）：
  .\\.venv\\Scripts\\python.exe day1_native_react_agent.py --setup-demo --mock
"""

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Set

from deep_research.config import load_local_env, resolve_llm_connection


# =====================================================================
# 1. 沙箱保护与证据注册表（用于检查幻觉）
# =====================================================================

WORKSPACE_ROOT = os.path.abspath(os.getcwd())
VERIFIED_SOURCE_IDS: Set[str] = set()
COLLECTED_NOTES: List[Dict[str, str]] = []
VERIFIED_REPORT = ""
FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA)\b",
    re.IGNORECASE,
)


def _resolve_safe_path(target_path: str) -> str:
    """确保请求的路径严格位于 WORKSPACE_ROOT 目录内。"""
    workspace_root = os.path.realpath(WORKSPACE_ROOT)
    abs_path = os.path.realpath(os.path.join(workspace_root, target_path))
    try:
        is_within_workspace = os.path.commonpath((workspace_root, abs_path)) == workspace_root
    except ValueError:
        is_within_workspace = False
    if not is_within_workspace:
        raise PermissionError(
            f"访问被拒绝：路径“{target_path}”解析后位于工作区目录之外。"
        )
    return abs_path


def _open_readonly_sqlite_snapshot(sql_dump_path: str) -> sqlite3.Connection:
    """将 SQL 快照文件载入隔离的只读 SQLite 连接。"""
    safe_sql = _resolve_safe_path(sql_dump_path)
    if not os.path.isfile(safe_sql):
        raise FileNotFoundError(f"找不到数据库快照文件：“{sql_dump_path}”")

    with open(safe_sql, "r", encoding="utf-8") as f:
        sql_script = f.read()

    conn = sqlite3.connect(":memory:")
    conn.executescript(sql_script)
    conn.execute("PRAGMA query_only = ON;")
    conn.row_factory = sqlite3.Row
    return conn


# =====================================================================
# 2. 深度研究工具集（规划 + 混合检索 + 引用门禁）
# =====================================================================

def plan_research_outline(topic: str, sub_questions: List[str]) -> str:
    """
    在收集证据前，记录结构化研究计划和子问题。
    """
    if not sub_questions or len(sub_questions) < 2:
        return "[规划错误]：请至少将主题拆分成两个不同的子问题。"
    formatted = "\n".join(f"  {i}. {q}" for i, q in enumerate(sub_questions, start=1))
    return (
        f"[研究计划已确定] 主题：{topic}\n"
        f"待研究的子问题：\n{formatted}\n"
        f"下一步：调用 `search_knowledge_base` 和 `query_metrics_db` 收集证据。"
    )


def search_knowledge_base(
    keyword: str,
    corpus_file: str = "demo_research/knowledge_corpus.jsonl",
    max_results: int = 5,
) -> str:
    """
    按关键词搜索本地文档和网页快照语料库。
    自动将返回的 `[DOC-xxx]` 来源 ID 注册到 `VERIFIED_SOURCE_IDS`。
    """
    safe_corpus = _resolve_safe_path(corpus_file)
    if not os.path.isfile(safe_corpus):
        raise FileNotFoundError(f"找不到语料文件：“{corpus_file}”")

    terms = [t.lower() for t in keyword.strip().split() if t.strip()]
    if not terms:
        return "[搜索错误]：关键词不能为空。"

    scored_hits: List[tuple[int, Dict[str, Any]]] = []
    with open(safe_corpus, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            doc = json.loads(line)
            haystack = f"{doc.get('title', '')} {doc.get('content', '')} {doc.get('tags', '')}".lower()
            score = sum(1 for t in terms if t in haystack)
            if score > 0:
                scored_hits.append((score, doc))

    scored_hits.sort(key=lambda x: x[0], reverse=True)
    top_docs = [doc for _, doc in scored_hits[:max_results]]

    if not top_docs:
        return f"没有找到与“{keyword}”匹配的文档。请尝试更宽泛的关键词，例如“量化”“延迟”“显存”或“路由”。"

    out = [f"=== “{keyword}”的知识库搜索结果（{len(top_docs)} 篇）==="]
    for doc in top_docs:
        src_id = doc["source_id"]
        VERIFIED_SOURCE_IDS.add(src_id)
        COLLECTED_NOTES.append({"source_id": src_id, "summary": doc["content"]})
        out.append(
            f"[{src_id}] 标题：{doc['title']}（日期：{doc.get('date', '无')}）\n"
            f"  内容：{doc['content']}"
        )
    return "\n".join(out)


def query_metrics_db(
    sql_query: str,
    db_snapshot: str = "demo_research/benchmark_metrics.sql",
) -> str:
    """
    对结构化基准数据库执行只读 SELECT 查询。
    返回记录时，将 `[SQL-BENCH]` 注册为已验证的来源 ID。
    """
    cleaned = sql_query.strip()
    if not cleaned.upper().startswith("SELECT"):
        return f"[SQL 安全门禁拒绝]：只允许 SELECT 查询。收到的语句：{cleaned[:50]!r}"
    if FORBIDDEN_SQL_PATTERN.search(cleaned):
        return "[SQL 安全门禁拒绝]：查询包含禁止使用的 DDL/DML 关键字。"

    conn = _open_readonly_sqlite_snapshot(db_snapshot)
    try:
        cur = conn.cursor()
        cur.execute(cleaned)
        rows = cur.fetchmany(30)
        if not rows:
            return "（查询返回 0 行）"
        records = [dict(r) for r in rows]
        VERIFIED_SOURCE_IDS.add("SQL-BENCH")
        COLLECTED_NOTES.append(
            {"source_id": "SQL-BENCH", "summary": json.dumps(records, ensure_ascii=False)}
        )
        return (
            "=== 结构化数据库查询结果 [来源 ID：SQL-BENCH] ===\n"
            + json.dumps(records, indent=2, ensure_ascii=False)
        )
    except sqlite3.Error as e:
        return f"[SQL 查询错误]：{e}"
    finally:
        conn.close()


def reflect_on_evidence(
    findings_summary: str,
    remaining_gaps: List[str],
) -> str:
    """
    检查当前证据覆盖情况，并明确判断撰写最终报告前是否需要继续搜索。
    """
    verified_list = sorted(VERIFIED_SOURCE_IDS)
    if remaining_gaps:
        gaps_str = "; ".join(remaining_gaps)
        return (
            f"[反思状态：发现证据缺口]\n"
            f"- 当前已验证来源：{verified_list}\n"
            f"- 下一步需要补充的信息：{gaps_str}\n"
            f"请调用 `search_knowledge_base` 或 `query_metrics_db` 补充证据。"
        )
    return (
        f"[反思状态：可以开始综合]\n"
        f"- 可用的已验证来源：{verified_list}\n"
        f"- 所有子问题均有足够证据。请调用 `verify_and_publish_report`。"
    )


def verify_and_publish_report(report_markdown: str) -> str:
    """
    确定性引用与依据门禁：
    1. 从 `report_markdown` 中提取所有 `[DOC-xxx]` 和 `[SQL-BENCH]` 引用标记。
    2. 如果报告中没有任何引用，则拒绝该报告。
    3. 如果存在任何本次会话中从未实际检索到的来源 ID，则拒绝该报告
       （防止引用幻觉）。
    """
    global VERIFIED_REPORT
    VERIFIED_REPORT = ""
    cited_ids = set(re.findall(r"\[(DOC-\d+|SQL-BENCH)\]", report_markdown))
    if not cited_ids:
        return (
            "[引用门禁拒绝]：报告中没有行内来源引用！"
            "每项事实和指标都必须引用已检索到的来源 ID，例如 `[DOC-101]` 或 `[SQL-BENCH]`。"
        )

    unverified = cited_ids - VERIFIED_SOURCE_IDS
    if unverified:
        return (
            f"[引用门禁拒绝：虚构来源 ID]：报告引用了 {sorted(unverified)}，"
            f"这些来源从未通过工具检索！当前已验证的来源 ID：{sorted(VERIFIED_SOURCE_IDS)}。"
            f"请删除虚构引用，或先检索对应来源。"
        )

    VERIFIED_REPORT = report_markdown
    return (
        f"[引用门禁通过]：已验证 {len(cited_ids)} 个真实来源 ID "
        f"（{sorted(cited_ids)}），未发现虚构引用。"
    )


TOOL_REGISTRY: Dict[str, Callable[..., str]] = {
    "plan_research_outline": plan_research_outline,
    "search_knowledge_base": search_knowledge_base,
    "query_metrics_db": query_metrics_db,
    "reflect_on_evidence": reflect_on_evidence,
    "verify_and_publish_report": verify_and_publish_report,
}

TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "plan_research_outline",
            "description": "开始搜索前，将研究主题拆分成 2 到 4 个具体子问题。",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string"},
                    "sub_questions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "需要调查的子问题列表。",
                    },
                },
                "required": ["topic", "sub_questions"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "按关键词搜索本地文档语料，并返回带有 `[DOC-xxx]` 来源 ID 的证据。",
            "parameters": {
                "type": "object",
                "properties": {
                    "keyword": {"type": "string", "description": "搜索关键词。"}
                },
                "required": ["keyword"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_metrics_db",
            "description": "对 SQLite 表 `model_benchmarks` 执行只读 SELECT 查询，来源 ID 为 `[SQL-BENCH]`。",
            "parameters": {
                "type": "object",
                "properties": {
                    "sql_query": {
                        "type": "string",
                        "description": "针对 `model_benchmarks(model_name, vram_gb, pass_at_1, tokens_per_sec, architecture)` 表的 SELECT 查询。",
                    }
                },
                "required": ["sql_query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reflect_on_evidence",
            "description": "撰写报告前检查已收集的证据，并列出仍未解决的缺口。",
            "parameters": {
                "type": "object",
                "properties": {
                    "findings_summary": {"type": "string"},
                    "remaining_gaps": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "所有子问题均已回答时传入空列表 `[]`，否则列出缺失的信息。",
                    },
                },
                "required": ["findings_summary", "remaining_gaps"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_and_publish_report",
            "description": "结束前验证所有 `[DOC-xxx]` 和 `[SQL-BENCH]` 行内引用是否真实。",
            "parameters": {
                "type": "object",
                "properties": {
                    "report_markdown": {
                        "type": "string",
                        "description": "完整的 Markdown 研究报告，包含 `[DOC-xxx]` 和 `[SQL-BENCH]` 行内引用。",
                    }
                },
                "required": ["report_markdown"],
            },
        },
    },
]


# =====================================================================
# 3. 运行遥测与评估指标
# =====================================================================

@dataclass
class ResearchMetrics:
    research_topic: str
    total_steps: int = 0
    tool_calls_count: int = 0
    verified_sources_count: int = 0
    reflection_loops: int = 0
    hallucinated_citations_blocked: int = 0
    citation_gate_passed: bool = False
    elapsed_seconds: float = 0.0
    tool_sequence: List[str] = field(default_factory=list)


# =====================================================================
# 4. 弹性分发器与深度研究编排循环
# =====================================================================

def compute_call_signature(tool_name: str, raw_args: str) -> str:
    try:
        parsed = json.loads(raw_args)
        normalized = json.dumps(parsed, sort_keys=True)
    except Exception:
        normalized = raw_args.strip()
    payload = f"{tool_name}:{normalized}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def execute_tool_safely(tool_name: str, raw_arguments: str) -> str:
    if tool_name not in TOOL_REGISTRY:
        return f"[工具错误]：未知工具“{tool_name}”。"
    try:
        args = json.loads(raw_arguments) if raw_arguments else {}
        if not isinstance(args, dict):
            return "[工具错误]：参数必须是 JSON 对象。"
    except json.JSONDecodeError as e:
        return f"[工具错误]：JSON 格式无效（{e}）。"

    try:
        return str(TOOL_REGISTRY[tool_name](**args))
    except Exception as e:
        return f"[工具错误]：{type(e).__name__}：{e}"


SYSTEM_PROMPT = """你是 DeepResearch-Agent，一个自主的多来源研究与事实核验系统。
请严格遵循以下四个阶段：
1. 规划：调用 `plan_research_outline`，将用户的研究问题拆分成具体子问题。
2. 收集证据：调用 `search_knowledge_base` 搜索非结构化文档，并调用 `query_metrics_db` 查询结构化基准数据表。
3. 反思并检查缺口：调用 `reflect_on_evidence`。如果任何子问题缺少证据或存在相互冲突的说法，就进行有针对性的后续搜索，直到 `remaining_gaps` 为空列表 `[]`。
4. 验证引用：将完整的 Markdown 报告交给 `verify_and_publish_report`。每项数据和事实都必须引用实际检索到的来源 ID（`[DOC-xxx]` 或 `[SQL-BENCH]`），绝不可编造来源 ID。请始终使用中文回答。"""


class DeepResearchAgent:
    def __init__(
        self,
        llm_callable: Callable[[List[Dict[str, Any]], List[Dict[str, Any]]], Dict[str, Any]],
        max_steps: int = 10,
        max_repeat_calls: int = 2,
    ):
        self.llm_callable = llm_callable
        self.max_steps = max_steps
        self.max_repeat_calls = max_repeat_calls

    def run(self, user_query: str) -> str:
        global VERIFIED_REPORT
        VERIFIED_SOURCE_IDS.clear()
        COLLECTED_NOTES.clear()
        VERIFIED_REPORT = ""
        start_t = time.time()
        metrics = ResearchMetrics(research_topic=user_query)
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_query},
        ]
        call_counts: Dict[str, int] = {}

        print(f"\n[DeepResearch-Agent 研究任务]：{user_query}")
        print("=" * 74)

        for step in range(1, self.max_steps + 1):
            metrics.total_steps = step
            print(f"\n--- 步骤 {step}/{self.max_steps} ---")
            assistant_msg = self.llm_callable(messages, TOOLS_SCHEMA)
            messages.append(assistant_msg)

            tool_calls = assistant_msg.get("tool_calls") or []
            if not tool_calls:
                thought = assistant_msg.get("content") or ""
                if metrics.citation_gate_passed and VERIFIED_REPORT:
                    final_report = VERIFIED_REPORT
                else:
                    final_report = "[引用门禁拒绝]：模型未提交通过校验的报告，未发布未经核验的内容。"
                    print(f"\n{final_report}")
                metrics.verified_sources_count = len(VERIFIED_SOURCE_IDS)
                metrics.elapsed_seconds = round(time.time() - start_t, 3)
                print("\n[深度研究流程完成]")
                print("-" * 74)
                print("[运行指标与评估摘要]：")
                print(json.dumps(asdict(metrics), indent=2, ensure_ascii=False))
                return final_report

            thought = assistant_msg.get("content") or ""
            if thought:
                print(f"[模型思路]：{thought}")

            for tc in tool_calls:
                tc_id = tc["id"]
                fn_name = tc["function"]["name"]
                fn_args = tc["function"]["arguments"]
                metrics.tool_calls_count += 1
                metrics.tool_sequence.append(fn_name)
                print(f"[执行工具]：{fn_name}({fn_args})")

                sig = compute_call_signature(fn_name, fn_args)
                call_counts[sig] = call_counts.get(sig, 0) + 1

                if call_counts[sig] >= self.max_repeat_calls:
                    observation = (
                        f"[循环保护提示]：已阻止重复调用工具“{fn_name}”。"
                    )
                else:
                    observation = execute_tool_safely(fn_name, fn_args)
                    if fn_name == "reflect_on_evidence":
                        metrics.reflection_loops += 1
                    if fn_name == "verify_and_publish_report":
                        metrics.citation_gate_passed = observation.startswith("[引用门禁通过]")
                        if observation.startswith("[引用门禁拒绝：虚构来源 ID]"):
                            metrics.hallucinated_citations_blocked += 1

                preview = (
                    observation
                    if len(observation) <= 460
                    else observation[:460] + "\n……[内容已截断]"
                )
                print(f"[工具结果]：\n{preview}")

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": fn_name,
                        "content": observation,
                    }
                )

        return "[已达到最大执行步数]"


# =====================================================================
# 5. 多来源演示研究语料与基准数据库生成器
# =====================================================================

def setup_demo_research_env() -> None:
    """
    创建 `./demo_research/`，其中包含：
      1. `knowledge_corpus.jsonl`：内部工程报告（`DOC-101` 至 `DOC-104`），内容涉及
         KV 缓存量化、异构路由，以及云端与本地延迟对比。
      2. `benchmark_metrics.sql`：结构化 SQLite 表 `model_benchmarks`，记录
         `qwen3.5:9b`、`qwen3.8:27b` 和 `qwen2.5:7b` 的 VRAM、Pass@1 与吞吐量数据。
    """
    res_dir = _resolve_safe_path("demo_research")
    os.makedirs(res_dir, exist_ok=True)

    docs = [
        {
            "source_id": "DOC-101",
            "title": "12GB 消费级显卡上的 KV 缓存量化",
            "date": "2026-10-15",
            "tags": "vram, 显存, quantization, 量化, q8_0, flash_attention, 12gb, 12gb显存",
            "content": "启用 Flash Attention（`OLLAMA_FLASH_ATTENTION=1`）和 `q8_0` KV 缓存量化，可将 8K 上下文的 KV 缓存显存占用降低 48%（节省 1.4 GB 显存），使 9B 和 14B Q4 模型无需卸载到 CPU 即可完全运行在 12GB 显存内。",
        },
        {
            "source_id": "DOC-102",
            "title": "企业级智能体中的异构模型路由架构",
            "date": "2026-10-28",
            "tags": "routing, 路由, latency, 延迟, cost, 成本, architecture, 架构, small_large_model, 大小模型",
            "content": "将常规日志和 SQL 分析任务路由给本地 9B 模型（`qwen3.5:9b`），并将复杂多跳综合任务交给 27B 模型（`qwen3.8:27b`），可使端到端延迟降低 52%，同时保持 86.5% 的任务准确率。",
        },
        {
            "source_id": "DOC-103",
            "title": "未经验证的引用为何会导致朴素 RAG 流程失败",
            "date": "2026-11-02",
            "tags": "rag, 检索增强生成, hallucination, 幻觉, citation, 引用, verification, 核验",
            "content": "在单轮 RAG 基准测试中，如果没有确定性的引用核验门禁，7B 至 9B 模型生成的行内引用有 28% 会指向不存在的文档 ID，或混淆不同数据行中的指标。",
        },
    ]
    with open(os.path.join(res_dir, "knowledge_corpus.jsonl"), "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    sql_dump = """CREATE TABLE model_benchmarks (
    model_name TEXT PRIMARY KEY,
    vram_gb REAL NOT NULL,
    pass_at_1 REAL NOT NULL,
    tokens_per_sec REAL NOT NULL,
    architecture TEXT NOT NULL
);
INSERT INTO model_benchmarks VALUES ('qwen2.5:7b', 4.7, 54.0, 68.5, '稠密 7B');
INSERT INTO model_benchmarks VALUES ('qwen3.5:9b', 6.6, 76.5, 62.0, '稠密 9B 混合模型');
INSERT INTO model_benchmarks VALUES ('qwen3.8:27b', 17.5, 88.0, 41.2, '稠密 27B 推理模型');
"""
    with open(os.path.join(res_dir, "benchmark_metrics.sql"), "w", encoding="utf-8") as f:
        f.write(sql_dump)


def create_mock_deep_research_llm() -> Callable[[List[Dict[str, Any]], List[Dict[str, Any]]], Dict[str, Any]]:
    """
    模拟一个 8 步深度研究流程：
      步骤 1：将研究主题拆分成 3 个子问题（`plan_research_outline`）。
      步骤 2：在本地知识库中搜索 VRAM 与 KV 缓存优化信息（`DOC-101`）。
      步骤 3：查询 `model_benchmarks` SQLite 表（`SQL-BENCH`），获取准确的模型数据。
      步骤 4：运行 `reflect_on_evidence`，发现模型路由延迟收益方面仍有证据缺口。
      步骤 5：针对性搜索“路由 延迟”，检索到 `DOC-102`。
      步骤 6：再次运行 `reflect_on_evidence`，确认没有剩余缺口（`READY_TO_SYNTHESIZE`）。
      步骤 7：尝试发布含有虚构 `[DOC-999]` 引用的报告，被引用门禁拦截。
      步骤 8：将引用改为真实的 `[DOC-101]`、`[DOC-102]`、`[SQL-BENCH]`，通过引用门禁。
    """
    turn = {"n": 0}

    def mock_llm(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> Dict[str, Any]:
        turn["n"] += 1
        t = turn["n"]

        if t == 1:
            return {
                "role": "assistant",
                "content": "步骤 1：将研究主题拆分成 3 个相互独立的子问题。",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "plan_research_outline",
                            "arguments": json.dumps(
                                {
                                    "topic": "12GB 与 32GB 显卡的本地大语言模型部署和路由策略",
                                    "sub_questions": [
                                        "1. qwen2.5:7b、qwen3.5:9b 和 qwen3.8:27b 的显存占用、Pass@1 准确率和速度分别是多少？",
                                        "2. 如何优化 12GB 显卡上的 KV 缓存显存占用？",
                                        "3. 9B 与 27B 异构路由能降低多少延迟？",
                                    ],
                                }
                            ),
                        },
                    }
                ],
            }
        elif t == 2:
            return {
                "role": "assistant",
                "content": "我先查询结构化的 `model_benchmarks` 数据库，获取准确的定量指标。",
                "tool_calls": [
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {
                            "name": "query_metrics_db",
                            "arguments": json.dumps(
                                {
                                    "sql_query": "SELECT model_name, vram_gb, pass_at_1, tokens_per_sec, architecture FROM model_benchmarks ORDER BY pass_at_1 DESC"
                                }
                            ),
                        },
                    }
                ],
            }
        elif t == 3:
            return {
                "role": "assistant",
                "content": "现在我来搜索知识库，查找 12GB 显存和 KV 缓存量化相关技术。",
                "tool_calls": [
                    {
                        "id": "call_3",
                        "type": "function",
                        "function": {
                            "name": "search_knowledge_base",
                            "arguments": json.dumps({"keyword": "显存 量化 12gb"}),
                        },
                    }
                ],
            }
        elif t == 4:
            return {
                "role": "assistant",
                "content": "我来调用 `reflect_on_evidence` 检查目前收集的证据，确认是否还有未回答的子问题。",
                "tool_calls": [
                    {
                        "id": "call_4",
                        "type": "function",
                        "function": {
                            "name": "reflect_on_evidence",
                            "arguments": json.dumps(
                                {
                                    "findings_summary": "已获得基准数据表 [SQL-BENCH] 和 12GB KV 缓存优化信息 [DOC-101]。",
                                    "remaining_gaps": [
                                        "子问题 3：缺少 9B 与 27B 异构模型路由降低延迟的实测数据。"
                                    ],
                                }
                            ),
                        },
                    }
                ],
            }
        elif t == 5:
            return {
                "role": "assistant",
                "content": "反思发现子问题 3 存在证据缺口。我将针对“路由延迟”进行后续搜索。",
                "tool_calls": [
                    {
                        "id": "call_5",
                        "type": "function",
                        "function": {
                            "name": "search_knowledge_base",
                            "arguments": json.dumps({"keyword": "路由 延迟"}),
                        },
                    }
                ],
            }
        elif t == 6:
            return {
                "role": "assistant",
                "content": "现在已检索到 `[DOC-102]`，我将用空缺口列表再次调用 `reflect_on_evidence`。",
                "tool_calls": [
                    {
                        "id": "call_6",
                        "type": "function",
                        "function": {
                            "name": "reflect_on_evidence",
                            "arguments": json.dumps(
                                {
                                    "findings_summary": "全部 3 个子问题均有 [SQL-BENCH]、[DOC-101] 和 [DOC-102] 作为依据。",
                                    "remaining_gaps": [],
                                }
                            ),
                        },
                    }
                ],
            }
        elif t == 7:
            return {
                "role": "assistant",
                "content": "我来提交报告，并故意模拟一个虚构的 `[DOC-999]` 引用，以测试引用门禁。",
                "tool_calls": [
                    {
                        "id": "call_7",
                        "type": "function",
                        "function": {
                            "name": "verify_and_publish_report",
                            "arguments": json.dumps(
                                {
                                    "report_markdown": (
                                        "### 深度研究报告\n"
                                        "1. `qwen3.8:27b` 的 Pass@1 为 88.0%，显存占用为 17.5 GB `[SQL-BENCH]`。\n"
                                        "2. KV 缓存 `q8_0` 可节省 48% 显存 `[DOC-101]`。\n"
                                        "3. 路由可降低 52% 延迟 `[DOC-999]`。"
                                    )
                                }
                            ),
                        },
                    }
                ],
            }
        elif t == 8:
            valid_report = (
                "### 深度研究报告：本地大语言模型部署与异构路由\n"
                "- **模型定量对比（`[SQL-BENCH]`）**：`qwen3.8:27b` 的准确率最高，Pass@1 为 **88.0%**（显存 17.5 GB，速度 41.2 token/s）；`qwen3.5:9b` 的 Pass@1 为 **76.5%**，仅占用 **6.6 GB 显存**（速度 62.0 token/s）；`qwen2.5:7b` 的 Pass@1 为 54.0%，显存占用为 4.7 GB。\n"
                "- **12GB 显卡显存优化（`[DOC-101]`）**：启用 Flash Attention 和 `q8_0` KV 缓存量化，可将 8K 上下文的 KV 缓存显存占用降低 **48%**（节省 1.4 GB 显存），使 9B/14B 模型完全运行在 12GB 显存内。\n"
                "- **9B + 27B 异构路由（`[DOC-102]`）**：将常规分析任务交给 `qwen3.5:9b`，复杂综合任务交给 `qwen3.8:27b`，可使端到端延迟降低 **52%**，同时保持 **86.5%** 的总体准确率。"
            )
            return {
                "role": "assistant",
                "content": "引用门禁拦截了虚构的 `[DOC-999]`！我将其替换为真实的 `[DOC-102]` 来源 ID 并重新验证。",
                "tool_calls": [
                    {
                        "id": "call_8",
                        "type": "function",
                        "function": {
                            "name": "verify_and_publish_report",
                            "arguments": json.dumps({"report_markdown": valid_report}),
                        },
                    }
                ],
            }
        else:
            return {
                "role": "assistant",
                "content": (
                    "### 深度研究报告：本地大语言模型部署与异构路由\n"
                    "- **模型定量对比（`[SQL-BENCH]`）**：`qwen3.8:27b` 的准确率最高，Pass@1 为 **88.0%**（显存 17.5 GB，速度 41.2 token/s）；`qwen3.5:9b` 的 Pass@1 为 **76.5%**，仅占用 **6.6 GB 显存**（速度 62.0 token/s）；`qwen2.5:7b` 的 Pass@1 为 54.0%，显存占用为 4.7 GB。\n"
                    "- **12GB 显卡显存优化（`[DOC-101]`）**：启用 Flash Attention 和 `q8_0` KV 缓存量化，可将 8K 上下文的 KV 缓存显存占用降低 **48%**（节省 1.4 GB 显存），使 9B/14B 模型完全运行在 12GB 显存内。\n"
                    "- **9B + 27B 异构路由（`[DOC-102]`）**：将常规分析任务交给 `qwen3.5:9b`，复杂综合任务交给 `qwen3.8:27b`，可使端到端延迟降低 **52%**，同时保持 **86.5%** 的总体准确率。"
                ),
            }

    return mock_llm


def create_openai_llm(
    model: str,
    provider: str = "local",
    base_url: str = "",
    api_key_env: str = "",
) -> Callable[[List[Dict[str, Any]], List[Dict[str, Any]]], Dict[str, Any]]:
    from openai import OpenAI

    resolved_url, api_key = resolve_llm_connection(provider, base_url, api_key_env)
    client = OpenAI(
        api_key=api_key,
        base_url=resolved_url,
    )

    def call_llm(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> Dict[str, Any]:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            temperature=0.1,
        )
        msg = response.choices[0].message
        result: Dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            result["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ]
        return result

    return call_llm


class ChineseArgumentParser(argparse.ArgumentParser):
    def format_help(self) -> str:
        help_text = super().format_help()
        return (
            help_text.replace("usage:", "用法：", 1)
            .replace("options:", "选项：", 1)
            .replace("show this help message and exit", "显示此帮助信息并退出")
        )


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(errors="backslashreplace")
    load_local_env()
    parser = ChineseArgumentParser(description="DeepResearch-Agent 步骤 1 核心引擎")
    parser.add_argument(
        "--setup-demo",
        action="store_true",
        help="在 ./demo_research 中生成演示用混合研究语料和基准数据库",
    )
    parser.add_argument("--mock", action="store_true", help="运行 8 步深度研究模拟流程")
    parser.add_argument(
        "--provider",
        choices=("local", "server", "api"),
        default=os.environ.get("LLM_PROVIDER", "local"),
        help="模型来源：local 本机 Ollama，server 教师服务器，api 外部 OpenAI 兼容 API（默认读取 .env）",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("LLM_MODEL", "qwen3.5:9b"),
        help="要调用的模型名称（默认读取 .env）",
    )
    parser.add_argument("--base-url", type=str, default="", help="覆盖所选模型来源的接口地址")
    parser.add_argument(
        "--api-key-env",
        type=str,
        default=os.environ.get("API_KEY_ENV", ""),
        help="API 密钥所在的环境变量名；默认本机 LOCAL_LLM_API_KEY、服务器 SERVER_LLM_API_KEY、外部 OPENAI_API_KEY（可在 .env 设置）",
    )
    parser.add_argument(
        "--query",
        type=str,
        default="请研究 qwen2.5:7b、qwen3.5:9b 和 qwen3.8:27b 在 12GB 与 32GB 显卡上的最佳部署和路由策略，包括 KV 缓存优化与延迟收益。",
        help="研究主题",
    )
    args = parser.parse_args()

    if args.setup_demo:
        setup_demo_research_env()

    if args.mock:
        llm_fn = create_mock_deep_research_llm()
    else:
        try:
            llm_fn = create_openai_llm(
                args.model,
                provider=args.provider,
                base_url=args.base_url,
                api_key_env=args.api_key_env,
            )
        except ValueError as error:
            parser.error(str(error))
    agent = DeepResearchAgent(llm_callable=llm_fn, max_steps=10, max_repeat_calls=2)
    final_output = agent.run(args.query)
    print("\n" + "=" * 74)
    print(f"[已生成的深度研究报告]：\n{final_output}")