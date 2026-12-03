import argparse
import json
import math
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .config import PROJECT_ROOT, load_local_env, resolve_llm_connection
from .graph import ResearchRuntime, _call_openai_chat, run_research_workflow
from .ollama import OllamaChatClient, strip_think_tags
from .planner import prepare_synthesis_context
from .retrievers import Evidence, HybridRetriever
from .verifier import CITATION_PATTERN, verify_citations


@dataclass(frozen=True)
class BenchmarkTopic:
    """单个多跳基准评测主题及黄金证据标准。"""

    topic_id: str
    category: str
    title: str
    query: str
    gold_source_ids: Tuple[str, ...]
    reference_facts: Tuple[str, ...] = ()


@dataclass(frozen=True)
class SystemSpec:
    """参与对比评测的单个系统配置（朴素 RAG 或 DeepResearch 变体）。"""

    system_id: str
    label: str
    kind: str  # "naive_rag" | "deep_research"
    provider: str = "api"
    model: str = "deepseek-chat"
    base_url: str = ""
    api_key_env: str = ""
    synthesis_provider: str = ""
    synthesis_model: str = ""
    synthesis_base_url: str = ""
    synthesis_api_key_env: str = ""
    max_reflections: int = 1
    top_k_local: int = 2
    max_results_per_query: int = 4


@dataclass(frozen=True)
class TopicEvalRecord:
    """单个系统在单个研究主题上的评测记录。"""

    system_id: str
    system_label: str
    topic_id: str
    category: str
    title: str
    latency_sec: float
    citation_precision: float
    hallucination_rate: float
    fabricated_citation_rate: float
    citation_gate_passed: bool
    context_recall: float
    fact_coverage: float
    retrieved_source_ids: Tuple[str, ...] = ()
    cited_source_ids: Tuple[str, ...] = ()
    unverified_source_ids: Tuple[str, ...] = ()
    gold_source_ids: Tuple[str, ...] = ()
    reflection_rounds: int = 0
    parallel_worker_runs: int = 0
    is_mock: bool = False
    error: str = ""


@dataclass(frozen=True)
class SystemSummary:
    """单个系统跨全部基准主题的聚合指标统计。"""

    system_id: str
    system_label: str
    topic_count: int
    success_count: int
    mean_citation_precision: float
    mean_hallucination_rate: float
    mean_fabricated_citation_rate: float
    citation_gate_pass_rate: float
    mean_context_recall: float
    mean_fact_coverage: float
    mean_latency_sec: float
    p50_latency_sec: float
    p95_latency_sec: float
    mean_reflection_rounds: float
    mean_worker_runs: float


class _OfflineBenchmarkWebSearch:
    """受控离线基准模式下的空网页检索器，避免外部网络波动干扰可复现对比。"""

    def search(self, query: str, max_results: int = 5) -> List[Evidence]:
        return []


def load_benchmark_topics(
    topics_path: Path = PROJECT_ROOT / "benchmarks" / "topics_20.json",
) -> List[BenchmarkTopic]:
    """加载并校验 JSON 格式的多跳研究基准主题集合。"""
    resolved = Path(topics_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"找不到基准主题文件：{resolved}")
    raw_items = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError("基准主题文件必须是非空 JSON 数组。")

    topics: List[BenchmarkTopic] = []
    seen_ids = set()
    for index, item in enumerate(raw_items, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"第 {index} 条基准主题必须是 JSON 对象。")
        topic_id = str(item.get("topic_id") or "").strip()
        category = str(item.get("category") or "").strip()
        title = str(item.get("title") or "").strip()
        query = str(item.get("query") or "").strip()
        gold_ids = tuple(str(x).strip() for x in (item.get("gold_source_ids") or ()) if str(x).strip())
        facts = tuple(str(x).strip() for x in (item.get("reference_facts") or ()) if str(x).strip())
        if not topic_id or not category or not title or not query or not gold_ids:
            raise ValueError(f"第 {index} 条基准主题缺少必要字段。")
        if topic_id in seen_ids:
            raise ValueError(f"基准主题编号重复：{topic_id}")
        seen_ids.add(topic_id)
        topics.append(
            BenchmarkTopic(
                topic_id=topic_id,
                category=category,
                title=title,
                query=query,
                gold_source_ids=gold_ids,
                reference_facts=facts,
            )
        )
    return topics


def evaluate_report_metrics(
    *,
    report: str,
    retrieved_source_ids: Sequence[str],
    context_source_ids: Sequence[str],
    gold_source_ids: Sequence[str],
    reference_facts: Sequence[str],
) -> Dict[str, Any]:
    """基于检索上下文与黄金来源确定性计算引用精确率、幻觉率、召回率与事实覆盖率。"""
    retrieved_set = set(retrieved_source_ids)
    context_set = set(context_source_ids) or retrieved_set
    gold_set = set(gold_source_ids)

    verification = verify_citations(report or "", context_set)
    cited_ids = set(CITATION_PATTERN.findall(report or ""))
    if cited_ids:
        verified_cited = cited_ids & context_set
        citation_precision = len(verified_cited) / len(cited_ids)
        fabricated_citation_rate = len(cited_ids - context_set) / len(cited_ids)
    else:
        citation_precision = 0.0
        fabricated_citation_rate = 0.0

    # 无任何可核验引用（裸答）记为最高幻觉风险 1.0；存在部分未核验引用时按未核验比例计分。
    hallucination_rate = 1.0 - citation_precision
    context_recall = (len(gold_set & retrieved_set) / len(gold_set)) if gold_set else 1.0

    normalized_report = (report or "").lower()
    if reference_facts:
        matched_facts = sum(
            1 for fact in reference_facts if fact.lower() in normalized_report
        )
        fact_coverage = matched_facts / len(reference_facts)
    else:
        fact_coverage = 1.0

    return {
        "citation_precision": round(citation_precision, 4),
        "hallucination_rate": round(hallucination_rate, 4),
        "fabricated_citation_rate": round(fabricated_citation_rate, 4),
        "citation_gate_passed": verification.passed,
        "context_recall": round(context_recall, 4),
        "fact_coverage": round(fact_coverage, 4),
        "cited_source_ids": tuple(sorted(verification.cited_ids)),
        "unverified_source_ids": tuple(sorted(verification.unverified_ids)),
    }


def _create_benchmark_web_search(web_mode: str) -> Any:
    normalized = web_mode.strip().lower()
    if normalized == "off":
        return _OfflineBenchmarkWebSearch()
    from .retrievers import DuckDuckGoSearch, TavilySearch
    import os

    if normalized == "duckduckgo":
        return DuckDuckGoSearch()
    if normalized == "tavily":
        api_key = os.environ.get("TAVILY_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "启用 --web-mode tavily 需要设置环境变量 TAVILY_API_KEY。"
            )
        return TavilySearch(api_key)
    raise ValueError(f"不支持的 web_mode：{web_mode}")


def _build_client_bundle(
    *,
    provider: str,
    model: str,
    base_url: str,
    api_key_env: str,
    context_budget: int,
    num_ctx: int,
    max_output_tokens: int,
    mock: bool,
) -> Tuple[Optional[Tuple[str, str]], Optional[OllamaChatClient]]:
    if mock:
        return None, None
    connection = resolve_llm_connection(
        provider,
        base_url=base_url,
        api_key_env=api_key_env,
    )
    ollama_client = None
    if provider == "local":
        ollama_client = OllamaChatClient(
            base_url=connection[0],
            model=model,
            num_ctx=max(num_ctx, context_budget + 2048),
            num_predict=max_output_tokens,
        )
    return connection, ollama_client


def run_naive_single_shot_rag(
    topic: BenchmarkTopic,
    spec: SystemSpec,
    *,
    workspace_root: Path,
    corpus_file: str,
    db_snapshot: str,
    web_mode: str,
    context_budget: int,
    num_ctx: int,
    max_output_tokens: int,
    mock: bool,
) -> TopicEvalRecord:
    """运行朴素单次 RAG 基线：整句一次 Top-K 检索、无 SQL 查询、无反思补证、无引用门禁重试。"""
    started = time.perf_counter()
    retriever = HybridRetriever(
        workspace_root=workspace_root,
        corpus_file=corpus_file,
        local_dir=None,
        db_snapshot=db_snapshot,
        web_search=_create_benchmark_web_search(web_mode),
    )
    retrieved_items: List[Evidence] = retriever.search_local(
        topic.query,
        max_results=spec.top_k_local,
    )
    if web_mode != "off":
        retrieved_items.extend(retriever.search_web(topic.query, max_results=1))

    if mock:
        if retrieved_items:
            bullets = [
                f"- {item.title}：{item.content[:220]} [{item.source_id}]"
                for item in retrieved_items
            ]
            report = f"## [模拟] 单次 RAG 回答：{topic.title}\n\n" + "\n".join(bullets)
        else:
            report = f"## [模拟] 单次 RAG 回答：{topic.title}\n\n未检索到匹配本地片段，无法提供来源编号。"
        context_ids = [item.source_id for item in retrieved_items]
    else:
        connection, ollama_client = _build_client_bundle(
            provider=spec.provider,
            model=spec.model,
            base_url=spec.base_url,
            api_key_env=spec.api_key_env,
            context_budget=context_budget,
            num_ctx=num_ctx,
            max_output_tokens=max_output_tokens,
            mock=False,
        )
        if retrieved_items:
            context = prepare_synthesis_context(
                topic.query,
                retrieved_items,
                context_budget,
            )
            messages = context.messages
            context_ids = [item.source_id for item in context.evidence]
        else:
            messages = [
                {
                    "role": "system",
                    "content": "你是中文技术研究助手。请尽量回答用户问题；只准使用给定资料中的来源编号。",
                },
                {
                    "role": "user",
                    "content": f"问题：{topic.query}\n\n（本次未检索到本地证据）",
                },
            ]
            context_ids = []

        if spec.provider == "local":
            if ollama_client is None:
                raise RuntimeError("本机 Ollama 客户端未初始化。")
            reply = ollama_client.chat(messages)
            report = strip_think_tags(reply.content)
        else:
            raw_content, _ = _call_openai_chat(spec.model, connection, messages)
            report = strip_think_tags(raw_content)

    latency = round(time.perf_counter() - started, 3)
    retrieved_ids = tuple(item.source_id for item in retrieved_items)
    metrics = evaluate_report_metrics(
        report=report,
        retrieved_source_ids=retrieved_ids,
        context_source_ids=context_ids,
        gold_source_ids=topic.gold_source_ids,
        reference_facts=topic.reference_facts,
    )
    return TopicEvalRecord(
        system_id=spec.system_id,
        system_label=spec.label,
        topic_id=topic.topic_id,
        category=topic.category,
        title=topic.title,
        latency_sec=latency,
        citation_precision=metrics["citation_precision"],
        hallucination_rate=metrics["hallucination_rate"],
        fabricated_citation_rate=metrics["fabricated_citation_rate"],
        citation_gate_passed=metrics["citation_gate_passed"],
        context_recall=metrics["context_recall"],
        fact_coverage=metrics["fact_coverage"],
        retrieved_source_ids=retrieved_ids,
        cited_source_ids=metrics["cited_source_ids"],
        unverified_source_ids=metrics["unverified_source_ids"],
        gold_source_ids=topic.gold_source_ids,
        reflection_rounds=0,
        parallel_worker_runs=1,
        is_mock=mock,
    )


def run_deep_research_topic_eval(
    topic: BenchmarkTopic,
    spec: SystemSpec,
    *,
    workspace_root: Path,
    corpus_file: str,
    db_snapshot: str,
    web_mode: str,
    context_budget: int,
    num_ctx: int,
    max_output_tokens: int,
    max_concurrency: int,
    mock: bool,
) -> TopicEvalRecord:
    """运行 DeepResearch-Agent（支持单模型或异构大小模型路由）并计算评测指标。"""
    started = time.perf_counter()
    connection, ollama_client = _build_client_bundle(
        provider=spec.provider,
        model=spec.model,
        base_url=spec.base_url,
        api_key_env=spec.api_key_env,
        context_budget=context_budget,
        num_ctx=num_ctx,
        max_output_tokens=max_output_tokens,
        mock=mock,
    )
    syn_provider = spec.synthesis_provider.strip()
    syn_model = spec.synthesis_model.strip()
    syn_connection = None
    syn_ollama = None
    if not mock and (syn_provider or syn_model):
        resolved_syn_provider = syn_provider or spec.provider
        resolved_syn_model = syn_model or spec.model
        syn_connection, syn_ollama = _build_client_bundle(
            provider=resolved_syn_provider,
            model=resolved_syn_model,
            base_url=spec.synthesis_base_url,
            api_key_env=spec.synthesis_api_key_env,
            context_budget=context_budget,
            num_ctx=num_ctx,
            max_output_tokens=max_output_tokens,
            mock=False,
        )
    else:
        resolved_syn_provider = syn_provider or None
        resolved_syn_model = syn_model

    retriever = HybridRetriever(
        workspace_root=workspace_root,
        corpus_file=corpus_file,
        local_dir=None,
        db_snapshot=db_snapshot,
        web_search=_create_benchmark_web_search(web_mode),
    )
    runtime = ResearchRuntime(
        retriever=retriever,
        provider=spec.provider,
        model=spec.model,
        connection=connection,
        ollama_client=ollama_client,
        mock=mock,
        max_results=spec.max_results_per_query,
        web_results=2 if web_mode != "off" else 1,
        context_budget=context_budget,
        max_reflections=spec.max_reflections,
        require_all_sources=False,
        synthesis_provider=resolved_syn_provider,
        synthesis_model=resolved_syn_model,
        synthesis_connection=syn_connection,
        synthesis_ollama_client=syn_ollama,
    )
    result = run_research_workflow(
        query=topic.query,
        runtime=runtime,
        workspace_root=workspace_root,
        checkpoint_db=":memory:",
        max_concurrency=max_concurrency or None,
    )
    latency = round(time.perf_counter() - started, 3)
    retrieved_ids = tuple(item.source_id for item in result.evidence)
    metrics = evaluate_report_metrics(
        report=result.report,
        retrieved_source_ids=retrieved_ids,
        context_source_ids=result.context_evidence_ids,
        gold_source_ids=topic.gold_source_ids,
        reference_facts=topic.reference_facts,
    )
    return TopicEvalRecord(
        system_id=spec.system_id,
        system_label=spec.label,
        topic_id=topic.topic_id,
        category=topic.category,
        title=topic.title,
        latency_sec=latency,
        citation_precision=metrics["citation_precision"],
        hallucination_rate=metrics["hallucination_rate"],
        fabricated_citation_rate=metrics["fabricated_citation_rate"],
        citation_gate_passed=metrics["citation_gate_passed"],
        context_recall=metrics["context_recall"],
        fact_coverage=metrics["fact_coverage"],
        retrieved_source_ids=retrieved_ids,
        cited_source_ids=metrics["cited_source_ids"],
        unverified_source_ids=metrics["unverified_source_ids"],
        gold_source_ids=topic.gold_source_ids,
        reflection_rounds=result.reflection_rounds,
        parallel_worker_runs=result.parallel_worker_runs,
        is_mock=mock,
    )


def summarize_records(
    specs: Sequence[SystemSpec],
    records: Sequence[TopicEvalRecord],
) -> List[SystemSummary]:
    """按评测系统聚合全部主题的核心质量与延迟指标。"""
    grouped: Dict[str, List[TopicEvalRecord]] = {spec.system_id: [] for spec in specs}
    for record in records:
        grouped.setdefault(record.system_id, []).append(record)

    summaries: List[SystemSummary] = []
    for spec in specs:
        items = grouped.get(spec.system_id) or []
        valid = [item for item in items if not item.error]
        if not valid:
            summaries.append(
                SystemSummary(
                    system_id=spec.system_id,
                    system_label=spec.label,
                    topic_count=len(items),
                    success_count=0,
                    mean_citation_precision=0.0,
                    mean_hallucination_rate=1.0,
                    mean_fabricated_citation_rate=0.0,
                    citation_gate_pass_rate=0.0,
                    mean_context_recall=0.0,
                    mean_fact_coverage=0.0,
                    mean_latency_sec=0.0,
                    p50_latency_sec=0.0,
                    p95_latency_sec=0.0,
                    mean_reflection_rounds=0.0,
                    mean_worker_runs=0.0,
                )
            )
            continue

        latencies = sorted(item.latency_sec for item in valid)
        p95_index = min(len(latencies) - 1, max(0, math.ceil(len(latencies) * 0.95) - 1))
        summaries.append(
            SystemSummary(
                system_id=spec.system_id,
                system_label=spec.label,
                topic_count=len(items),
                success_count=len(valid),
                mean_citation_precision=round(
                    statistics.mean(item.citation_precision for item in valid), 4
                ),
                mean_hallucination_rate=round(
                    statistics.mean(item.hallucination_rate for item in valid), 4
                ),
                mean_fabricated_citation_rate=round(
                    statistics.mean(item.fabricated_citation_rate for item in valid), 4
                ),
                citation_gate_pass_rate=round(
                    sum(1 for item in valid if item.citation_gate_passed) / len(valid), 4
                ),
                mean_context_recall=round(
                    statistics.mean(item.context_recall for item in valid), 4
                ),
                mean_fact_coverage=round(
                    statistics.mean(item.fact_coverage for item in valid), 4
                ),
                mean_latency_sec=round(statistics.mean(latencies), 3),
                p50_latency_sec=round(statistics.median(latencies), 3),
                p95_latency_sec=round(latencies[p95_index], 3),
                mean_reflection_rounds=round(
                    statistics.mean(item.reflection_rounds for item in valid), 2
                ),
                mean_worker_runs=round(
                    statistics.mean(item.parallel_worker_runs for item in valid), 2
                ),
            )
        )
    return summaries


def _format_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def render_benchmark_markdown_report(
    *,
    specs: Sequence[SystemSpec],
    topics: Sequence[BenchmarkTopic],
    records: Sequence[TopicEvalRecord],
    summaries: Sequence[SystemSummary],
    web_mode: str,
    mock: bool,
) -> str:
    """生成可直接纳入仓库发布与答辩展示的简体中文基准评测报告。"""
    mode_banner = (
        "> [!WARNING]\n> 当前报告基于 **`--mock` 模拟生成模式**产出，仅用于离线验证评测流水线、数据结构与召回逻辑，不可替代真实大模型端到端评测成绩。\n"
        if mock
        else "> [!NOTE]\n> 当前报告基于**真实大模型推理与确定性多源检索**端到端运行生成。\n"
    )
    lines: List[str] = [
        "# DeepResearch-Agent 20 主题多跳基准评测报告",
        "",
        mode_banner.rstrip(),
        "",
        f"- **评测主题数**：{len(topics)} 个（跨 4 大工程类别）",
        f"- **对比系统数**：{len(specs)} 组",
        f"- **网页检索模式**：`{web_mode}`（默认 `off` 用于保证 100% 可复现本地/SQL 多跳对比，也可设为 `tavily` 联合公网实测）",
        "",
        "## 一、核心指标总览对比",
        "",
        "| 评测系统 | 有效完成 | 引用精确率 | 幻觉率 | 门禁通过率 | 上下文召回率 | 关键事实覆盖 | 平均延迟 (s) | P95 延迟 (s) | 平均子图数 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for summary in summaries:
        lines.append(
            f"| {summary.system_label} | {summary.success_count}/{summary.topic_count} | "
            f"{_format_pct(summary.mean_citation_precision)} | "
            f"{_format_pct(summary.mean_hallucination_rate)} | "
            f"{_format_pct(summary.citation_gate_pass_rate)} | "
            f"{_format_pct(summary.mean_context_recall)} | "
            f"{_format_pct(summary.mean_fact_coverage)} | "
            f"{summary.mean_latency_sec:.2f} | {summary.p95_latency_sec:.2f} | "
            f"{summary.mean_worker_runs:.1f} |"
        )

    categories = list(dict.fromkeys(topic.category for topic in topics))
    lines.extend(
        [
            "",
            "## 二、分主题类别表现（上下文召回率 / 引用精确率）",
            "",
            "| 主题类别 | " + " | ".join(spec.label for spec in specs) + " |",
            "| :--- | " + " | ".join(":---:" for _ in specs) + " |",
        ]
    )
    record_map: Dict[Tuple[str, str], TopicEvalRecord] = {
        (record.system_id, record.topic_id): record for record in records
    }
    for category in categories:
        cat_topics = [topic for topic in topics if topic.category == category]
        cells: List[str] = []
        for spec in specs:
            cat_records = [
                record_map[(spec.system_id, topic.topic_id)]
                for topic in cat_topics
                if (spec.system_id, topic.topic_id) in record_map
                and not record_map[(spec.system_id, topic.topic_id)].error
            ]
            if not cat_records:
                cells.append("N/A")
            else:
                recall = statistics.mean(r.context_recall for r in cat_records)
                prec = statistics.mean(r.citation_precision for r in cat_records)
                cells.append(f"召回 {_format_pct(recall)} / 精确 {_format_pct(prec)}")
        lines.append(f"| {category} | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## 三、20 主题逐题明细对比",
            "",
            "| 编号 | 主题标题 | " + " | ".join(f"{spec.system_id} (召回/精确/耗时)" for spec in specs) + " |",
            "| :--- | :--- | " + " | ".join(":---:" for _ in specs) + " |",
        ]
    )
    for topic in topics:
        row_cells: List[str] = []
        for spec in specs:
            rec = record_map.get((spec.system_id, topic.topic_id))
            if rec is None:
                row_cells.append("-")
            elif rec.error:
                row_cells.append("ERR")
            else:
                gate_icon = "✅" if rec.citation_gate_passed else "⚠️"
                row_cells.append(
                    f"{gate_icon} {_format_pct(rec.context_recall)} / {_format_pct(rec.citation_precision)} / {rec.latency_sec:.2f}s"
                )
        lines.append(f"| {topic.topic_id} | {topic.title} | " + " | ".join(row_cells) + " |")

    lines.extend(
        [
            "",
            "## 四、指标口径说明",
            "",
            "- **引用精确率（Citation Precision）**：`已核验合法引用 ID 数 / 报告中出现的不重复引用 ID 总数`（若报告没有任何可识别引用则记 `0.0%`）。",
            "- **幻觉率（Hallucination Rate）**：`1 - 引用精确率`，同时体现“虚构不存在 ID”与“无证据裸答”两类风险。",
            "- **上下文召回率（Context Recall）**：`实际命中并保留的黄金来源数 / 该主题标注的黄金来源总数`。",
            "- **关键事实覆盖（Fact Coverage）**：生成报告正文涵盖基准参考事实锚点的比例。",
            "",
        ]
    )
    return "\n".join(lines)


def build_preset_specs(
    preset: str,
    *,
    primary_provider: str = "",
    primary_model: str = "",
    primary_base_url: str = "",
    primary_api_key_env: str = "",
    routed_synthesis_provider: str = "",
    routed_synthesis_model: str = "",
    routed_synthesis_base_url: str = "",
    routed_synthesis_api_key_env: str = "",
    max_reflections: int = 1,
    systems_filter: Sequence[str] = (),
) -> List[SystemSpec]:
    """根据预设路线或命令行覆盖参数构建对比系统列表。"""
    normalized = preset.strip().lower()
    if normalized == "local_9b_27b":
        base_specs = [
            SystemSpec(
                system_id="naive_rag",
                label="朴素单次 RAG（9B）",
                kind="naive_rag",
                provider=primary_provider or "local",
                model=primary_model or "qwen3.5:9b",
                base_url=primary_base_url,
                api_key_env=primary_api_key_env,
            ),
            SystemSpec(
                system_id="deep_research_single",
                label="DeepResearch 单模型（9B）",
                kind="deep_research",
                provider=primary_provider or "local",
                model=primary_model or "qwen3.5:9b",
                base_url=primary_base_url,
                api_key_env=primary_api_key_env,
                max_reflections=max_reflections,
            ),
            SystemSpec(
                system_id="deep_research_routed",
                label="DeepResearch 异构路由（9B+27B）",
                kind="deep_research",
                provider=primary_provider or "local",
                model=primary_model or "qwen3.5:9b",
                base_url=primary_base_url,
                api_key_env=primary_api_key_env,
                synthesis_provider=routed_synthesis_provider or "server",
                synthesis_model=routed_synthesis_model or "qwen3.8:27b",
                synthesis_base_url=routed_synthesis_base_url,
                synthesis_api_key_env=routed_synthesis_api_key_env,
                max_reflections=max_reflections,
            ),
        ]
    elif normalized == "hybrid_9b_api":
        base_specs = [
            SystemSpec(
                system_id="naive_rag",
                label="朴素单次 RAG（9B）",
                kind="naive_rag",
                provider=primary_provider or "local",
                model=primary_model or "qwen3.5:9b",
                base_url=primary_base_url,
                api_key_env=primary_api_key_env,
            ),
            SystemSpec(
                system_id="deep_research_single",
                label="DeepResearch 单模型（9B）",
                kind="deep_research",
                provider=primary_provider or "local",
                model=primary_model or "qwen3.5:9b",
                base_url=primary_base_url,
                api_key_env=primary_api_key_env,
                max_reflections=max_reflections,
            ),
            SystemSpec(
                system_id="deep_research_routed",
                label="DeepResearch 异构路由（9B+API）",
                kind="deep_research",
                provider=primary_provider or "local",
                model=primary_model or "qwen3.5:9b",
                base_url=primary_base_url,
                api_key_env=primary_api_key_env,
                synthesis_provider=routed_synthesis_provider or "api",
                synthesis_model=routed_synthesis_model or "deepseek-chat",
                synthesis_base_url=routed_synthesis_base_url,
                synthesis_api_key_env=routed_synthesis_api_key_env,
                max_reflections=max_reflections,
            ),
        ]
    elif normalized == "single_local_9b":
        base_specs = [
            SystemSpec(
                system_id="naive_rag",
                label="朴素单次 RAG（9B）",
                kind="naive_rag",
                provider=primary_provider or "local",
                model=primary_model or "qwen3.5:9b",
                base_url=primary_base_url,
                api_key_env=primary_api_key_env,
            ),
            SystemSpec(
                system_id="deep_research_single",
                label="DeepResearch（9B）",
                kind="deep_research",
                provider=primary_provider or "local",
                model=primary_model or "qwen3.5:9b",
                base_url=primary_base_url,
                api_key_env=primary_api_key_env,
                max_reflections=max_reflections,
            ),
        ]
    elif normalized == "api_default":
        base_specs = [
            SystemSpec(
                system_id="naive_rag",
                label="朴素单次 RAG（API）",
                kind="naive_rag",
                provider=primary_provider or "api",
                model=primary_model or "deepseek-chat",
                base_url=primary_base_url,
                api_key_env=primary_api_key_env,
            ),
            SystemSpec(
                system_id="deep_research_single",
                label="DeepResearch（API）",
                kind="deep_research",
                provider=primary_provider or "api",
                model=primary_model or "deepseek-chat",
                base_url=primary_base_url,
                api_key_env=primary_api_key_env,
                max_reflections=max_reflections,
            ),
        ]
        if routed_synthesis_model.strip() or routed_synthesis_provider.strip():
            base_specs.append(
                SystemSpec(
                    system_id="deep_research_routed",
                    label="DeepResearch 异构路由",
                    kind="deep_research",
                    provider=primary_provider or "api",
                    model=primary_model or "deepseek-chat",
                    base_url=primary_base_url,
                    api_key_env=primary_api_key_env,
                    synthesis_provider=routed_synthesis_provider or (primary_provider or "api"),
                    synthesis_model=routed_synthesis_model.strip() or (primary_model or "deepseek-chat"),
                    synthesis_base_url=routed_synthesis_base_url,
                    synthesis_api_key_env=routed_synthesis_api_key_env,
                    max_reflections=max_reflections,
                )
            )
    else:
        raise ValueError(f"不支持的评测预设：{preset}")

    if not systems_filter:
        return base_specs
    allowed = {item.strip() for item in systems_filter if item.strip()}
    filtered = [spec for spec in base_specs if spec.system_id in allowed]
    if not filtered:
        raise ValueError(f"未匹配到任何有效评测系统：{sorted(allowed)}")
    return filtered


def _load_cached_records(cache_path: Path) -> Dict[Tuple[str, str], TopicEvalRecord]:
    cached: Dict[Tuple[str, str], TopicEvalRecord] = {}
    if not cache_path.is_file():
        return cached
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        rec = TopicEvalRecord(
            system_id=str(item["system_id"]),
            system_label=str(item["system_label"]),
            topic_id=str(item["topic_id"]),
            category=str(item["category"]),
            title=str(item["title"]),
            latency_sec=float(item["latency_sec"]),
            citation_precision=float(item["citation_precision"]),
            hallucination_rate=float(item["hallucination_rate"]),
            fabricated_citation_rate=float(item["fabricated_citation_rate"]),
            citation_gate_passed=bool(item["citation_gate_passed"]),
            context_recall=float(item["context_recall"]),
            fact_coverage=float(item["fact_coverage"]),
            retrieved_source_ids=tuple(item.get("retrieved_source_ids") or ()),
            cited_source_ids=tuple(item.get("cited_source_ids") or ()),
            unverified_source_ids=tuple(item.get("unverified_source_ids") or ()),
            gold_source_ids=tuple(item.get("gold_source_ids") or ()),
            reflection_rounds=int(item.get("reflection_rounds") or 0),
            parallel_worker_runs=int(item.get("parallel_worker_runs") or 0),
            is_mock=bool(item.get("is_mock", False)),
            error=str(item.get("error") or ""),
        )
        if not rec.error:
            cached[(rec.system_id, rec.topic_id)] = rec
    return cached


def run_benchmark_suite(
    *,
    specs: Sequence[SystemSpec],
    topics: Sequence[BenchmarkTopic],
    workspace_root: Path = PROJECT_ROOT,
    corpus_file: str = "benchmarks/benchmark_corpus.jsonl",
    db_snapshot: str = "benchmarks/benchmark_metrics.sql",
    web_mode: str = "off",
    context_budget: int = 8192,
    num_ctx: int = 16384,
    max_output_tokens: int = 2048,
    max_concurrency: int = 2,
    mock: bool = False,
    resume: bool = False,
    cache_path: Path = PROJECT_ROOT / ".deep_research" / "benchmark_cache" / "progress.jsonl",
    output_report: Optional[Path] = None,
    output_json: Optional[Path] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """执行完整多主题对比基准测试，支持增量落盘与断点续跑。"""
    resolved_cache = Path(cache_path).resolve()
    resolved_cache.parent.mkdir(parents=True, exist_ok=True)
    cached_map = _load_cached_records(resolved_cache) if resume else {}
    if not resume and resolved_cache.exists():
        resolved_cache.write_text("", encoding="utf-8")

    records: List[TopicEvalRecord] = []
    for spec in specs:
        for index, topic in enumerate(topics, start=1):
            key = (spec.system_id, topic.topic_id)
            if key in cached_map:
                record = cached_map[key]
                records.append(record)
                if verbose:
                    print(
                        f"[跳过已缓存] {spec.system_id} | {topic.topic_id} "
                        f"({index}/{len(topics)})",
                        flush=True,
                    )
                continue

            if verbose:
                print(
                    f"[正在评测] {spec.system_id} | {topic.topic_id} "
                    f"({index}/{len(topics)})：{topic.title}",
                    flush=True,
                )
            try:
                if spec.kind == "naive_rag":
                    record = run_naive_single_shot_rag(
                        topic,
                        spec,
                        workspace_root=workspace_root,
                        corpus_file=corpus_file,
                        db_snapshot=db_snapshot,
                        web_mode=web_mode,
                        context_budget=context_budget,
                        num_ctx=num_ctx,
                        max_output_tokens=max_output_tokens,
                        mock=mock,
                    )
                elif spec.kind == "deep_research":
                    record = run_deep_research_topic_eval(
                        topic,
                        spec,
                        workspace_root=workspace_root,
                        corpus_file=corpus_file,
                        db_snapshot=db_snapshot,
                        web_mode=web_mode,
                        context_budget=context_budget,
                        num_ctx=num_ctx,
                        max_output_tokens=max_output_tokens,
                        max_concurrency=max_concurrency,
                        mock=mock,
                    )
                else:
                    raise ValueError(f"不支持的系统类型：{spec.kind}")
            except Exception as error:
                record = TopicEvalRecord(
                    system_id=spec.system_id,
                    system_label=spec.label,
                    topic_id=topic.topic_id,
                    category=topic.category,
                    title=topic.title,
                    latency_sec=0.0,
                    citation_precision=0.0,
                    hallucination_rate=1.0,
                    fabricated_citation_rate=0.0,
                    citation_gate_passed=False,
                    context_recall=0.0,
                    fact_coverage=0.0,
                    gold_source_ids=topic.gold_source_ids,
                    is_mock=mock,
                    error=str(error),
                )

            records.append(record)
            with resolved_cache.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")

            if verbose:
                if record.error:
                    print(f"  -> 失败：{record.error}", flush=True)
                else:
                    print(
                        f"  -> 召回 {_format_pct(record.context_recall)} | "
                        f"精确 {_format_pct(record.citation_precision)} | "
                        f"幻觉 {_format_pct(record.hallucination_rate)} | "
                        f"门禁={'通过' if record.citation_gate_passed else '拦截'} | "
                        f"耗时 {record.latency_sec:.2f}s",
                        flush=True,
                    )

    summaries = summarize_records(specs, records)
    markdown_report = render_benchmark_markdown_report(
        specs=specs,
        topics=topics,
        records=records,
        summaries=summaries,
        web_mode=web_mode,
        mock=mock,
    )

    if output_report is not None:
        report_path = Path(output_report).resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(markdown_report, encoding="utf-8")

    payload = {
        "mock": mock,
        "web_mode": web_mode,
        "topic_count": len(topics),
        "specs": [asdict(item) for item in specs],
        "summaries": [asdict(item) for item in summaries],
        "records": [asdict(item) for item in records],
    }
    if output_json is not None:
        json_path = Path(output_json).resolve()
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return {
        "payload": payload,
        "summaries": summaries,
        "records": records,
        "markdown": markdown_report,
    }


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DeepResearch-Agent Step 6：20 主题基准评测与性能对比工具",
    )
    parser.add_argument(
        "--preset",
        choices=("api_default", "single_local_9b", "local_9b_27b", "hybrid_9b_api"),
        default="api_default",
        help="评测对比预设路线（默认 api_default；可选 single_local_9b、local_9b_27b 或 hybrid_9b_api）",
    )
    parser.add_argument(
        "--systems",
        default="",
        help="逗号分隔的对比系统 ID 过滤（如 naive_rag,deep_research_single,deep_research_routed）",
    )
    parser.add_argument("--primary-provider", default="", help="覆盖主模型后端来源（local/server/api）")
    parser.add_argument("--primary-model", default="", help="覆盖主模型名称（如 qwen3.5:9b 或 deepseek-chat）")
    parser.add_argument("--primary-base-url", default="", help="覆盖主模型接口地址")
    parser.add_argument("--primary-api-key-env", default="", help="覆盖主模型密钥环境变量名")
    parser.add_argument("--routed-synthesis-provider", default="", help="覆盖路由终稿模型后端来源")
    parser.add_argument("--routed-synthesis-model", default="", help="覆盖路由终稿模型名称（如 qwen3.8:27b）")
    parser.add_argument("--routed-synthesis-base-url", default="", help="覆盖路由终稿模型接口地址")
    parser.add_argument("--routed-synthesis-api-key-env", default="", help="覆盖路由终稿模型密钥环境变量名")
    parser.add_argument(
        "--topics",
        type=Path,
        default=PROJECT_ROOT / "benchmarks" / "topics_20.json",
        help="多跳基准主题 JSON 路径",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="评测前 N 个主题（默认 20，全部评测）",
    )
    parser.add_argument(
        "--web-mode",
        choices=("off", "tavily", "duckduckgo"),
        default="off",
        help="评测时网页检索模式（默认 off 以保证完全可复现；可选 tavily 或 duckduckgo）",
    )
    parser.add_argument("--max-reflections", type=int, default=1, help="DeepResearch 最大反思补证轮数")
    parser.add_argument("--max-concurrency", type=int, default=2, help="LangGraph 最大并发节点数")
    parser.add_argument("--context-budget", type=int, default=8192, help="上下文 token 预算")
    parser.add_argument("--num-ctx", type=int, default=16384, help="Ollama 上下文窗口大小")
    parser.add_argument("--max-output-tokens", type=int, default=2048, help="模型单次最大输出 token 数")
    parser.add_argument("--resume", action="store_true", help="从基准缓存断点继续评测未完成条目")
    parser.add_argument("--mock", action="store_true", help="使用模拟模型跑通评测框架自检（不替代真实成绩）")
    parser.add_argument(
        "--cache-file",
        type=Path,
        default=PROJECT_ROOT / ".deep_research" / "benchmark_cache" / "progress.jsonl",
        help="增量评测缓存 JSONL 文件路径",
    )
    parser.add_argument(
        "--output-report",
        type=Path,
        default=None,
        help="输出 Markdown 基准报告路径（真实模式默认 benchmarks/benchmark_report.md）",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="输出结构化 JSON 评测结果路径",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    load_local_env()
    args = _parse_args(argv)
    if args.limit < 1:
        print("参数错误：--limit 必须大于 0。", file=sys.stderr)
        return 2
    if args.max_reflections < 0:
        print("参数错误：--max-reflections 不能小于 0。", file=sys.stderr)
        return 2
    if args.max_concurrency < 0:
        print("参数错误：--max-concurrency 不能小于 0。", file=sys.stderr)
        return 2

    topics = load_benchmark_topics(args.topics)[: args.limit]
    systems_filter = [item.strip() for item in args.systems.split(",") if item.strip()]
    try:
        specs = build_preset_specs(
            args.preset,
            primary_provider=args.primary_provider,
            primary_model=args.primary_model,
            primary_base_url=args.primary_base_url,
            primary_api_key_env=args.primary_api_key_env,
            routed_synthesis_provider=args.routed_synthesis_provider,
            routed_synthesis_model=args.routed_synthesis_model,
            routed_synthesis_base_url=args.routed_synthesis_base_url,
            routed_synthesis_api_key_env=args.routed_synthesis_api_key_env,
            max_reflections=args.max_reflections,
            systems_filter=systems_filter,
        )
    except ValueError as error:
        print(f"参数错误：{error}", file=sys.stderr)
        return 2

    output_report = args.output_report or (
        PROJECT_ROOT / ".deep_research" / "mock_benchmark_report.md"
        if args.mock
        else PROJECT_ROOT / "benchmarks" / "benchmark_report.md"
    )
    output_json = args.output_json or (
        PROJECT_ROOT / ".deep_research" / "mock_benchmark_results.json"
        if args.mock
        else PROJECT_ROOT / "benchmarks" / "benchmark_results.json"
    )

    outcome = run_benchmark_suite(
        specs=specs,
        topics=topics,
        workspace_root=PROJECT_ROOT,
        corpus_file="benchmarks/benchmark_corpus.jsonl",
        db_snapshot="benchmarks/benchmark_metrics.sql",
        web_mode=args.web_mode,
        context_budget=args.context_budget,
        num_ctx=args.num_ctx,
        max_output_tokens=args.max_output_tokens,
        max_concurrency=args.max_concurrency,
        mock=args.mock,
        resume=args.resume,
        cache_path=args.cache_file,
        output_report=output_report,
        output_json=output_json,
        verbose=True,
    )
    print("\n=== 基准评测汇总 ===", flush=True)
    for summary in outcome["summaries"]:
        print(
            f"{summary.system_label}: 完成 {summary.success_count}/{summary.topic_count}, "
            f"引用精确率={_format_pct(summary.mean_citation_precision)}, "
            f"幻觉率={_format_pct(summary.mean_hallucination_rate)}, "
            f"召回率={_format_pct(summary.mean_context_recall)}, "
            f"平均延迟={summary.mean_latency_sec:.2f}s",
            flush=True,
        )
    print(f"Markdown 报告已保存至：{output_report}", flush=True)
    print(f"JSON 明细已保存至：{output_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
