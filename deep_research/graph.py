import operator
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import (
    Annotated,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
    TypedDict,
    Union,
)

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from .ollama import OllamaChatClient, strip_think_tags
from .planner import (
    EvidenceReview,
    ResearchPlan,
    build_plan_messages,
    build_review_prompt_parts,
    create_mock_report,
    create_research_plan,
    create_research_plan_with_ollama,
    parse_plan_json,
    parse_review_json,
    prepare_evidence_context,
    prepare_synthesis_context,
    review_evidence_with_ollama,
)
from .retrievers import Evidence, HybridRetriever, _safe_path
from .verifier import verify_citations

EvidenceRecord = Dict[str, str]


class WorkerInputState(TypedDict):
    sub_query: str
    query_index: int
    round_index: int
    include_sql: bool


class WorkerOutputState(TypedDict):
    worker_outputs: Annotated[List[Dict[str, Any]], operator.add]


class WorkerSubgraphState(TypedDict):
    sub_query: str
    query_index: int
    round_index: int
    include_sql: bool
    local_records: List[EvidenceRecord]
    web_records: List[EvidenceRecord]
    sql_records: List[EvidenceRecord]
    worker_outputs: Annotated[List[Dict[str, Any]], operator.add]


class ResearchGraphState(TypedDict):
    topic: str
    sub_queries: List[str]
    pending_queries: List[str]
    executed_queries: List[str]
    round_index: int
    worker_outputs: Annotated[List[Dict[str, Any]], operator.add]
    evidence: List[EvidenceRecord]
    conflicts: List[str]
    unresolved_gaps: List[str]
    reflection_rounds: int
    report: str
    context_evidence_ids: List[str]
    synthesis_tokens: int
    citation_gate_passed: bool
    cited_source_ids: List[str]
    unverified_source_ids: List[str]
    verification_message: str


@dataclass
class ResearchRuntime:
    """LangGraph 研究工作流所需的运行时依赖与执行参数。"""

    retriever: HybridRetriever
    provider: str
    model: str = ""
    connection: Optional[Tuple[str, str]] = None
    ollama_client: Optional[OllamaChatClient] = None
    mock: bool = False
    max_results: int = 5
    web_results: int = 3
    context_budget: int = 8192
    max_reflections: int = 2
    require_all_sources: bool = False
    synthesis_provider: Optional[str] = None
    synthesis_model: str = ""
    synthesis_connection: Optional[Tuple[str, str]] = None
    synthesis_ollama_client: Optional[OllamaChatClient] = None
    custom_planner: Optional[Callable[[str], ResearchPlan]] = None
    custom_reviewer: Optional[
        Callable[[str, ResearchPlan, Sequence[Evidence], int], EvidenceReview]
    ] = None


@dataclass(frozen=True)
class WorkflowResult:
    """LangGraph 完整执行或断点恢复后的结构化研究结果。"""

    topic: str
    sub_queries: Tuple[str, ...]
    evidence: Tuple[Evidence, ...]
    conflicts: Tuple[str, ...]
    unresolved_gaps: Tuple[str, ...]
    reflection_rounds: int
    report: str
    context_evidence_ids: Tuple[str, ...]
    synthesis_tokens: int
    citation_gate_passed: bool
    cited_source_ids: Tuple[str, ...]
    unverified_source_ids: Tuple[str, ...]
    verification_message: str
    thread_id: str
    checkpoint_db: str
    checkpoint_count: int
    parallel_worker_runs: int
    resumed_from_checkpoint: bool


def evidence_to_record(item: Evidence) -> EvidenceRecord:
    """将 Evidence 数据类转换为可被 SQLite 检查点安全序列化的纯字典。"""
    return {
        "source_id": item.source_id,
        "source_type": item.source_type,
        "title": item.title,
        "content": item.content,
        "url": item.url,
    }


def record_to_evidence(record: EvidenceRecord) -> Evidence:
    """将检查点中保存的字典记录还原为 Evidence 对象。"""
    return Evidence(
        source_id=str(record["source_id"]),
        source_type=str(record["source_type"]),
        title=str(record["title"]),
        content=str(record["content"]),
        url=str(record.get("url", "")),
    )


def merge_worker_outputs_deterministically(
    worker_outputs: Sequence[Dict[str, Any]],
) -> List[EvidenceRecord]:
    """按轮次、子问题序号与检索词确定性排序各并行子图结果，并按 source_id 去重。"""
    sorted_batches = sorted(
        worker_outputs,
        key=lambda batch: (
            int(batch.get("round_index", 0)),
            int(batch.get("query_index", 0)),
            str(batch.get("sub_query", "")),
        ),
    )
    merged: List[EvidenceRecord] = []
    seen_ids = set()
    for batch in sorted_batches:
        for record in batch.get("evidence", []):
            source_id = str(record["source_id"])
            if source_id in seen_ids:
                continue
            seen_ids.add(source_id)
            merged.append(
                {
                    "source_id": source_id,
                    "source_type": str(record["source_type"]),
                    "title": str(record["title"]),
                    "content": str(record["content"]),
                    "url": str(record.get("url", "")),
                }
            )
    return merged


def _call_openai_chat(
    model: str,
    connection: Optional[Tuple[str, str]],
    messages: List[Dict[str, str]],
) -> Tuple[str, int]:
    """调用 OpenAI 兼容聊天接口并返回文本与输入 token 数。"""
    try:
        from openai import OpenAI, OpenAIError
    except ImportError as error:
        raise RuntimeError(
            "缺少 OpenAI 兼容 API 客户端，请先运行：.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt"
        ) from error

    if connection is None:
        raise RuntimeError("模型连接配置未初始化。")
    base_url, api_key = connection
    client = OpenAI(api_key=api_key, base_url=base_url)
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.1,
        )
    except OpenAIError as error:
        raise RuntimeError(f"调用模型接口失败：{error}") from error
    content = response.choices[0].message.content or ""
    usage = getattr(response, "usage", None)
    actual_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    return content, actual_tokens


def synthesize_report(
    topic: str,
    evidence: Sequence[Evidence],
    context_budget: int,
    provider: str,
    model: str = "",
    connection: Optional[Tuple[str, str]] = None,
    ollama_client: Optional[OllamaChatClient] = None,
    mock: bool = False,
    unresolved_gaps: Optional[Sequence[str]] = None,
    conflicts: Optional[Sequence[str]] = None,
) -> Tuple[str, List[Evidence], int]:
    """在上下文预算内综合证据生成报告，并对本机模型执行真实 token 校准与引用修正重试。"""
    token_budget = context_budget
    if mock:
        context = prepare_synthesis_context(
            topic,
            evidence,
            token_budget,
            unresolved_gaps=unresolved_gaps,
            conflicts=conflicts,
        )
        return (
            create_mock_report(topic, context.evidence),
            list(context.evidence),
            context.estimated_tokens,
        )

    if provider == "local":
        if ollama_client is None:
            raise RuntimeError("本机 Ollama 客户端未初始化。")
        citation_feedback = ""
        for attempt in range(3):
            context = prepare_synthesis_context(
                topic,
                evidence,
                token_budget,
                unresolved_gaps=unresolved_gaps,
                citation_feedback=citation_feedback,
                conflicts=conflicts,
            )
            reply = ollama_client.chat(context.messages)
            if reply.prompt_eval_tokens and reply.prompt_eval_tokens > context_budget:
                token_budget = max(
                    256,
                    int(token_budget * context_budget / reply.prompt_eval_tokens * 0.85),
                )
                if attempt == 2:
                    raise RuntimeError(
                        "本机模型实际输入 token 数连续超过 --context-budget；"
                        "请增大预算或减少检索结果。"
                    )
                continue

            verification = verify_citations(
                reply.content,
                (item.source_id for item in context.evidence),
            )
            if verification.passed:
                return (
                    reply.content,
                    list(context.evidence),
                    reply.prompt_eval_tokens or context.estimated_tokens,
                )
            if attempt == 2:
                raise RuntimeError(
                    f"本机模型连续未能通过引用核验（{verification.message}）；已由引用门禁拦截，"
                    "请降低报告复杂度或提高模型规模后重试。"
                )
            citation_feedback = (
                f"上一版草稿未通过引用核验：{verification.message}"
                "请严格仅引用下方 <evidence> 中列出的来源 ID（例如 [DOC-...]、[WEB-...]、[SQL-...]），"
                "不要遗漏引用，也不要编造未出现的来源 ID。"
            )
        raise RuntimeError("本机模型未能在上下文预算内完成报告生成。")

    citation_feedback = ""
    for attempt in range(3):
        context = prepare_synthesis_context(
            topic,
            evidence,
            token_budget,
            unresolved_gaps=unresolved_gaps,
            citation_feedback=citation_feedback,
            conflicts=conflicts,
        )
        raw_report, actual_tokens = _call_openai_chat(model, connection, context.messages)
        report = strip_think_tags(raw_report)
        if not report:
            raise RuntimeError("报告模型返回了空内容。")
        verification = verify_citations(
            report,
            (item.source_id for item in context.evidence),
        )
        if verification.passed or attempt == 2:
            return report, list(context.evidence), actual_tokens or context.estimated_tokens
        citation_feedback = (
            f"上一版草稿未通过引用核验：{verification.message}"
            "请严格仅引用下方 <evidence> 中列出的来源 ID（例如 [DOC-...]、[WEB-...]、[SQL-...]），"
            "不要遗漏引用，也不要编造未出现的来源 ID。"
        )
    raise RuntimeError("报告模型未能完成报告生成。")


def build_worker_subgraph(runtime: ResearchRuntime):
    """构建单个子问题的并发多源取证子图（local + web + sql）。"""

    def retrieve_local(state: WorkerSubgraphState) -> Dict[str, List[EvidenceRecord]]:
        try:
            items = runtime.retriever.search_local(
                state["sub_query"],
                max_results=runtime.max_results,
            )
        except FileNotFoundError:
            if runtime.require_all_sources:
                raise
            items = ()
        return {"local_records": [evidence_to_record(item) for item in items]}

    def retrieve_web(state: WorkerSubgraphState) -> Dict[str, List[EvidenceRecord]]:
        items = runtime.retriever.search_web(
            state["sub_query"],
            max_results=runtime.web_results,
        )
        return {"web_records": [evidence_to_record(item) for item in items]}

    def retrieve_sql(state: WorkerSubgraphState) -> Dict[str, List[EvidenceRecord]]:
        if not state.get("include_sql"):
            return {"sql_records": []}
        try:
            items = runtime.retriever.database.search()
        except FileNotFoundError:
            if runtime.require_all_sources:
                raise
            items = ()
        return {"sql_records": [evidence_to_record(item) for item in items]}

    def finalize_worker(state: WorkerSubgraphState) -> WorkerOutputState:
        combined = (
            list(state.get("local_records") or [])
            + list(state.get("web_records") or [])
            + list(state.get("sql_records") or [])
        )
        batch: Dict[str, Any] = {
            "round_index": int(state["round_index"]),
            "query_index": int(state["query_index"]),
            "sub_query": state["sub_query"],
            "thread_name": threading.current_thread().name,
            "evidence": combined,
        }
        return {"worker_outputs": [batch]}

    subgraph = StateGraph(
        WorkerSubgraphState,
        input_schema=WorkerInputState,
        output_schema=WorkerOutputState,
    )
    subgraph.add_node("retrieve_local", retrieve_local)
    subgraph.add_node("retrieve_web", retrieve_web)
    subgraph.add_node("retrieve_sql", retrieve_sql)
    subgraph.add_node("finalize_worker", finalize_worker)

    subgraph.add_edge(START, "retrieve_local")
    subgraph.add_edge(START, "retrieve_web")
    subgraph.add_edge(START, "retrieve_sql")
    subgraph.add_edge("retrieve_local", "finalize_worker")
    subgraph.add_edge("retrieve_web", "finalize_worker")
    subgraph.add_edge("retrieve_sql", "finalize_worker")
    subgraph.add_edge("finalize_worker", END)
    return subgraph.compile()


def _run_planner(topic: str, runtime: ResearchRuntime) -> ResearchPlan:
    if runtime.custom_planner is not None:
        return runtime.custom_planner(topic)
    if runtime.ollama_client is not None:
        plan, _ = create_research_plan_with_ollama(topic, runtime.ollama_client)
        return plan
    if not runtime.mock and runtime.provider in ("server", "api"):
        raw_content, _ = _call_openai_chat(
            runtime.model,
            runtime.connection,
            build_plan_messages(topic),
        )
        return parse_plan_json(raw_content, topic)
    return create_research_plan(topic)


def _run_reviewer(
    topic: str,
    plan: ResearchPlan,
    evidence: Sequence[Evidence],
    round_index: int,
    runtime: ResearchRuntime,
) -> EvidenceReview:
    if runtime.custom_reviewer is not None:
        return runtime.custom_reviewer(topic, plan, evidence, round_index)
    if runtime.ollama_client is not None:
        review, _, _ = review_evidence_with_ollama(
            topic,
            plan,
            evidence,
            runtime.ollama_client,
            runtime.context_budget,
        )
        return review
    if not runtime.mock and runtime.provider in ("server", "api"):
        system_prompt, prefix = build_review_prompt_parts(topic, plan)
        context = prepare_evidence_context(
            system_prompt,
            prefix,
            evidence,
            runtime.context_budget,
        )
        raw_content, _ = _call_openai_chat(
            runtime.model,
            runtime.connection,
            context.messages,
        )
        return parse_review_json(raw_content)
    return EvidenceReview(conflicts=(), remaining_gaps=(), follow_up_queries=())


def _dispatch_workers_from_state(state: ResearchGraphState) -> List[Send]:
    round_index = int(state.get("round_index", 0))
    return [
        Send(
            "research_worker",
            {
                "sub_query": sub_query,
                "query_index": index,
                "round_index": round_index,
                "include_sql": round_index == 0 and index == 0,
            },
        )
        for index, sub_query in enumerate(state.get("pending_queries") or [])
    ]


def _route_after_review_from_state(state: ResearchGraphState) -> Union[List[Send], str]:
    pending = state.get("pending_queries") or []
    if pending:
        round_index = int(state.get("round_index", 0))
        return [
            Send(
                "research_worker",
                {
                    "sub_query": sub_query,
                    "query_index": index,
                    "round_index": round_index,
                    "include_sql": False,
                },
            )
            for index, sub_query in enumerate(pending)
        ]
    return "synthesize"


def _readonly_checkpoint_node(state: ResearchGraphState) -> Dict[str, Any]:
    raise RuntimeError("只读检查点图不支持执行节点。")


def build_checkpoint_inspector_graph(checkpointer: Any):
    """构建仅用于只读查询 SQLite 检查点真实状态与 snapshot.next 的轻量骨架图。"""
    builder = StateGraph(ResearchGraphState)
    builder.add_node("plan", _readonly_checkpoint_node)
    builder.add_node("research_worker", _readonly_checkpoint_node)
    builder.add_node("merge_evidence", _readonly_checkpoint_node)
    builder.add_node("review_evidence", _readonly_checkpoint_node)
    builder.add_node("synthesize", _readonly_checkpoint_node)
    builder.add_node("verify", _readonly_checkpoint_node)

    builder.add_edge(START, "plan")
    builder.add_conditional_edges("plan", _dispatch_workers_from_state, ["research_worker"])
    builder.add_edge("research_worker", "merge_evidence")
    builder.add_edge("merge_evidence", "review_evidence")
    builder.add_conditional_edges(
        "review_evidence",
        _route_after_review_from_state,
        ["research_worker", "synthesize"],
    )
    builder.add_edge("synthesize", "verify")
    builder.add_edge("verify", END)
    return builder.compile(checkpointer=checkpointer)


def build_research_graph(runtime: ResearchRuntime, checkpointer: Any):
    """构建带 Send() Map-Reduce 并行子图与 SQLite 检查点的研究状态图。"""
    worker_subgraph = build_worker_subgraph(runtime)

    def plan_node(state: ResearchGraphState) -> Dict[str, Any]:
        plan = _run_planner(state["topic"], runtime)
        queries = list(plan.sub_queries)
        return {
            "topic": plan.topic,
            "sub_queries": queries,
            "pending_queries": queries,
            "executed_queries": [],
            "round_index": 0,
            "reflection_rounds": 0,
            "conflicts": [],
            "unresolved_gaps": [],
        }

    def merge_evidence_node(state: ResearchGraphState) -> Dict[str, Any]:
        merged = merge_worker_outputs_deterministically(state.get("worker_outputs") or [])
        if int(state.get("round_index", 0)) == 0:
            if not merged:
                raise RuntimeError(
                    "未能从网页、本地文档或 SQLite 检索到任何可引用来源；请检查网络或更换研究关键词。"
                )
            if runtime.require_all_sources:
                source_types = {record["source_type"] for record in merged}
                if "web" not in source_types:
                    raise RuntimeError("网页搜索没有返回可引用来源；请检查网络或更换研究关键词。")
                if "local" not in source_types:
                    raise RuntimeError("本地文档没有匹配结果；请检查研究关键词或本地资料目录。")
                if "sql" not in source_types:
                    raise RuntimeError("SQLite 数据源没有返回记录；请检查本地数据库文件和数据表。")

        executed = list(
            dict.fromkeys(
                list(state.get("executed_queries") or [])
                + list(state.get("pending_queries") or [])
            )
        )
        return {
            "evidence": merged,
            "executed_queries": executed,
            "pending_queries": [],
        }

    def review_evidence_node(state: ResearchGraphState) -> Dict[str, Any]:
        sub_queries = tuple(state.get("sub_queries") or (state["topic"],))
        plan = ResearchPlan(topic=state["topic"], sub_queries=sub_queries)
        evidence_items = [
            record_to_evidence(record) for record in (state.get("evidence") or [])
        ]
        round_index = int(state.get("round_index", 0))
        review = _run_reviewer(
            state["topic"],
            plan,
            evidence_items,
            round_index,
            runtime,
        )

        executed_set = {
            item.strip()
            for item in (state.get("executed_queries") or [])
            if item.strip()
        }
        raw_candidates = (
            list(review.follow_up_queries)
            or list(review.remaining_gaps)
            or list(review.conflicts)
        )
        next_queries: List[str] = []
        for candidate in raw_candidates:
            normalized = candidate.strip()
            if normalized and normalized not in executed_set and normalized not in next_queries:
                next_queries.append(normalized)
            if len(next_queries) >= 5:
                break

        has_issues = bool(review.conflicts or review.remaining_gaps)
        next_reflection = int(state.get("reflection_rounds", 0)) + 1
        if has_issues and next_queries and round_index < runtime.max_reflections:
            return {
                "conflicts": list(review.conflicts),
                "unresolved_gaps": list(review.remaining_gaps),
                "pending_queries": next_queries,
                "round_index": round_index + 1,
                "reflection_rounds": next_reflection,
            }
        return {
            "conflicts": list(review.conflicts),
            "unresolved_gaps": list(review.remaining_gaps),
            "pending_queries": [],
            "reflection_rounds": next_reflection,
        }

    def synthesize_node(state: ResearchGraphState) -> Dict[str, Any]:
        evidence_items = [
            record_to_evidence(record) for record in (state.get("evidence") or [])
        ]
        active_provider = (runtime.synthesis_provider or "").strip() or runtime.provider
        active_model = runtime.synthesis_model.strip() or runtime.model
        active_connection = (
            runtime.synthesis_connection
            if runtime.synthesis_connection is not None
            else runtime.connection
        )
        active_ollama = (
            runtime.synthesis_ollama_client
            if runtime.synthesis_ollama_client is not None
            else runtime.ollama_client
        )
        report, context_evidence, synthesis_tokens = synthesize_report(
            topic=state["topic"],
            evidence=evidence_items,
            context_budget=runtime.context_budget,
            provider=active_provider,
            model=active_model,
            connection=active_connection,
            ollama_client=active_ollama,
            mock=runtime.mock,
            unresolved_gaps=state.get("unresolved_gaps") or (),
            conflicts=state.get("conflicts") or (),
        )
        return {
            "report": report,
            "context_evidence_ids": [item.source_id for item in context_evidence],
            "synthesis_tokens": synthesis_tokens,
        }

    def verify_node(state: ResearchGraphState) -> Dict[str, Any]:
        verification = verify_citations(
            state.get("report", ""),
            state.get("context_evidence_ids") or (),
        )
        return {
            "citation_gate_passed": verification.passed,
            "cited_source_ids": sorted(verification.cited_ids),
            "unverified_source_ids": sorted(verification.unverified_ids),
            "verification_message": verification.message,
        }

    builder = StateGraph(ResearchGraphState)
    builder.add_node("plan", plan_node)
    builder.add_node("research_worker", worker_subgraph)
    builder.add_node("merge_evidence", merge_evidence_node)
    builder.add_node("review_evidence", review_evidence_node)
    builder.add_node("synthesize", synthesize_node)
    builder.add_node("verify", verify_node)

    builder.add_edge(START, "plan")
    builder.add_conditional_edges("plan", _dispatch_workers_from_state, ["research_worker"])
    builder.add_edge("research_worker", "merge_evidence")
    builder.add_edge("merge_evidence", "review_evidence")
    builder.add_conditional_edges(
        "review_evidence",
        _route_after_review_from_state,
        ["research_worker", "synthesize"],
    )
    builder.add_edge("synthesize", "verify")
    builder.add_edge("verify", END)
    return builder.compile(checkpointer=checkpointer)


def _notify_updates(
    chunk: Dict[str, Any],
    on_update: Optional[Callable[[str, Dict[str, Any]], None]],
) -> None:
    if on_update is None or not isinstance(chunk, dict):
        return
    for node_name, update in chunk.items():
        on_update(node_name, update if isinstance(update, dict) else {})


def _resolve_checkpoint_connection(
    workspace_root: Path,
    checkpoint_db: str,
    resume: bool,
) -> Tuple[str, str]:
    configured = checkpoint_db.strip()
    if configured == ":memory:":
        if resume:
            raise ValueError("内存检查点 (:memory:) 不支持跨进程恢复，请指定 SQLite 文件路径。")
        return ":memory:", ":memory:"
    db_path = _safe_path(workspace_root, configured)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return str(db_path), str(db_path)


def run_research_workflow(
    query: str,
    runtime: ResearchRuntime,
    workspace_root: Path,
    checkpoint_db: str = ".deep_research/checkpoints.sqlite",
    thread_id: str = "",
    resume: bool = False,
    on_update: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    max_concurrency: Optional[int] = None,
) -> WorkflowResult:
    """运行基于 LangGraph 的 Map-Reduce 并行研究工作流，或从 SQLite 检查点恢复。"""
    from langgraph.checkpoint.sqlite import SqliteSaver

    if max_concurrency is not None and max_concurrency < 1:
        raise ValueError("最大并发节点数必须大于 0。")

    resolved_thread_id = thread_id.strip()
    if resume and not resolved_thread_id:
        raise ValueError("启用 --resume 时必须通过 --thread-id 指定要恢复的线程 ID。")
    if not resume and not query.strip():
        raise ValueError("研究主题不能为空。")
    if not resolved_thread_id:
        resolved_thread_id = f"research-{uuid.uuid4().hex[:12]}"

    conn_str, display_db = _resolve_checkpoint_connection(
        workspace_root,
        checkpoint_db,
        resume,
    )

    with SqliteSaver.from_conn_string(conn_str) as checkpointer:
        graph = build_research_graph(runtime, checkpointer)
        config: Dict[str, Any] = {
            "configurable": {"thread_id": resolved_thread_id},
            "recursion_limit": max(25, (runtime.max_reflections + 2) * 10),
        }
        if max_concurrency is not None:
            config["max_concurrency"] = max_concurrency

        resumed = False
        if resume:
            snapshot = graph.get_state(config)
            if not snapshot.values:
                raise ValueError(
                    f"在 {display_db} 中找不到线程 ID 为 {resolved_thread_id} 的检查点记录。"
                )
            resumed = True
            if snapshot.next:
                if on_update is not None:
                    on_update(
                        "resume",
                        {
                            "thread_id": resolved_thread_id,
                            "pending_nodes": list(snapshot.next),
                            "completed": False,
                        },
                    )
                for chunk in graph.stream(None, config=config, stream_mode="updates"):
                    _notify_updates(chunk, on_update)
            elif on_update is not None:
                on_update(
                    "resume",
                    {
                        "thread_id": resolved_thread_id,
                        "pending_nodes": [],
                        "completed": True,
                    },
                )
        else:
            if on_update is not None:
                on_update(
                    "init",
                    {
                        "thread_id": resolved_thread_id,
                        "checkpoint_db": display_db,
                    },
                )
            initial_state: Dict[str, Any] = {
                "topic": query.strip(),
                "sub_queries": [],
                "pending_queries": [],
                "executed_queries": [],
                "round_index": 0,
                "worker_outputs": [],
                "evidence": [],
                "conflicts": [],
                "unresolved_gaps": [],
                "reflection_rounds": 0,
                "report": "",
                "context_evidence_ids": [],
                "synthesis_tokens": 0,
                "citation_gate_passed": False,
                "cited_source_ids": [],
                "unverified_source_ids": [],
                "verification_message": "",
            }
            for chunk in graph.stream(initial_state, config=config, stream_mode="updates"):
                _notify_updates(chunk, on_update)
 
        final_snapshot = graph.get_state(config)
        values = dict(final_snapshot.values)
        checkpoint_count = sum(1 for _ in graph.get_state_history(config))

    evidence_items = tuple(
        record_to_evidence(record) for record in (values.get("evidence") or [])
    )
    return WorkflowResult(
        topic=str(values.get("topic", "")),
        sub_queries=tuple(values.get("sub_queries") or ()),
        evidence=evidence_items,
        conflicts=tuple(values.get("conflicts") or ()),
        unresolved_gaps=tuple(values.get("unresolved_gaps") or ()),
        reflection_rounds=int(values.get("reflection_rounds", 0)),
        report=str(values.get("report", "")),
        context_evidence_ids=tuple(values.get("context_evidence_ids") or ()),
        synthesis_tokens=int(values.get("synthesis_tokens", 0)),
        citation_gate_passed=bool(values.get("citation_gate_passed", False)),
        cited_source_ids=tuple(values.get("cited_source_ids") or ()),
        unverified_source_ids=tuple(values.get("unverified_source_ids") or ()),
        verification_message=str(values.get("verification_message", "")),
        thread_id=resolved_thread_id,
        checkpoint_db=display_db,
        checkpoint_count=checkpoint_count,
        parallel_worker_runs=len(values.get("worker_outputs") or []),
        resumed_from_checkpoint=resumed,
    )
