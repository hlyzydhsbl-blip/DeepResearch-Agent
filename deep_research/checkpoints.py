import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from .graph import build_checkpoint_inspector_graph, record_to_evidence
from .retrievers import Evidence, _safe_path


@dataclass(frozen=True)
class CheckpointThreadSummary:
    """SQLite 检查点中单个研究会话线程的摘要信息。"""

    thread_id: str
    updated_at: str
    topic: str
    step: int
    evidence_count: int
    reflection_rounds: int
    parallel_worker_runs: int
    citation_gate_passed: bool
    report_length: int
    completed: bool
    pending_nodes: Tuple[str, ...]
    source_counts: Dict[str, int]


@dataclass(frozen=True)
class ReflectionRoundView:
    """单轮并行检索与冲突/缺口审查在反思树中的结构化节点。"""

    round_index: int
    queries: Tuple[str, ...]
    workers: Tuple[Dict[str, Any], ...]
    conflicts: Tuple[str, ...]
    unresolved_gaps: Tuple[str, ...]
    follow_up_queries: Tuple[str, ...]


@dataclass(frozen=True)
class CheckpointDetail:
    """单个研究会话线程从 SQLite 检查点还原的完整详情与反思树。"""

    thread_id: str
    checkpoint_db: str
    checkpoint_count: int
    updated_at: str
    topic: str
    sub_queries: Tuple[str, ...]
    evidence: Tuple[Evidence, ...]
    source_counts: Dict[str, int]
    conflicts: Tuple[str, ...]
    unresolved_gaps: Tuple[str, ...]
    reflection_rounds: int
    parallel_worker_runs: int
    report: str
    context_evidence_ids: Tuple[str, ...]
    synthesis_tokens: int
    citation_gate_passed: bool
    cited_source_ids: Tuple[str, ...]
    unverified_source_ids: Tuple[str, ...]
    verification_message: str
    completed: bool
    pending_queries: Tuple[str, ...]
    reflection_tree: Tuple[ReflectionRoundView, ...]
    pending_nodes: Tuple[str, ...] = ()


def _resolve_existing_db(workspace_root: Path, checkpoint_db: str) -> Path:
    configured = checkpoint_db.strip()
    if not configured or configured == ":memory:":
        raise ValueError("必须指定有效的 SQLite 检查点文件路径。")
    return _safe_path(workspace_root, configured)


def _count_source_types(evidence_records: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    counts = {"web": 0, "local": 0, "sql": 0}
    for item in evidence_records:
        source_type = str(item.get("source_type", ""))
        if source_type in counts:
            counts[source_type] += 1
    return counts


def _build_reflection_tree(parent_tuples: Sequence[Any]) -> Tuple[ReflectionRoundView, ...]:
    if not parent_tuples:
        return ()

    latest_values = (parent_tuples[-1].checkpoint or {}).get("channel_values") or {}
    sub_queries = tuple(str(item) for item in (latest_values.get("sub_queries") or ()))
    worker_outputs = latest_values.get("worker_outputs") or []

    workers_by_round: Dict[int, List[Dict[str, Any]]] = {}
    for batch in worker_outputs:
        round_idx = int(batch.get("round_index", 0))
        batch_evidence = batch.get("evidence") or []
        workers_by_round.setdefault(round_idx, []).append(
            {
                "query_index": int(batch.get("query_index", 0)),
                "sub_query": str(batch.get("sub_query", "")),
                "thread_name": str(batch.get("thread_name", "")),
                "evidence_ids": [str(item.get("source_id", "")) for item in batch_evidence],
                "evidence_count": len(batch_evidence),
            }
        )
    for round_batches in workers_by_round.values():
        round_batches.sort(key=lambda item: (item["query_index"], item["sub_query"]))

    reviews_by_round: Dict[int, Dict[str, Tuple[str, ...]]] = {}
    prev_reflection_rounds = 0
    for item in parent_tuples:
        values = (item.checkpoint or {}).get("channel_values") or {}
        current_rounds = int(values.get("reflection_rounds") or 0)
        if current_rounds > prev_reflection_rounds:
            review_idx = current_rounds - 1
            reviews_by_round[review_idx] = {
                "conflicts": tuple(str(x) for x in (values.get("conflicts") or ())),
                "unresolved_gaps": tuple(str(x) for x in (values.get("unresolved_gaps") or ())),
                "follow_up_queries": tuple(str(x) for x in (values.get("pending_queries") or ())),
            }
            prev_reflection_rounds = current_rounds

    round_indices = sorted(
        set(workers_by_round.keys())
        | set(reviews_by_round.keys())
        | ({0} if sub_queries else set())
    )
    rounds: List[ReflectionRoundView] = []
    for round_idx in round_indices:
        workers = tuple(workers_by_round.get(round_idx, []))
        if round_idx == 0:
            queries = sub_queries
        else:
            prev_follow_ups = reviews_by_round.get(round_idx - 1, {}).get("follow_up_queries") or ()
            queries = prev_follow_ups or tuple(worker["sub_query"] for worker in workers)
        review_info = reviews_by_round.get(round_idx, {})
        rounds.append(
            ReflectionRoundView(
                round_index=round_idx,
                queries=queries,
                workers=workers,
                conflicts=review_info.get("conflicts", ()),
                unresolved_gaps=review_info.get("unresolved_gaps", ()),
                follow_up_queries=review_info.get("follow_up_queries", ()),
            )
        )
    return tuple(rounds)


def list_checkpoint_threads(
    workspace_root: Path,
    checkpoint_db: str = ".deep_research/checkpoints.sqlite",
    limit: int = 30,
) -> List[CheckpointThreadSummary]:
    """列出 SQLite 检查点数据库中最近的研究会话线程摘要。"""
    if limit < 1:
        raise ValueError("查询线程数量上限必须大于 0。")
    db_path = _resolve_existing_db(workspace_root, checkpoint_db)
    if not db_path.is_file():
        return []

    connection = sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)
    try:
        has_table = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'checkpoints'"
        ).fetchone()
        if not has_table:
            return []
        rows = connection.execute(
            "SELECT thread_id FROM checkpoints GROUP BY thread_id ORDER BY MAX(rowid) DESC LIMIT ?",
            (limit,),
        ).fetchall()
        thread_ids = [str(row[0]) for row in rows if row[0]]
    finally:
        connection.close()

    if not thread_ids:
        return []

    from langgraph.checkpoint.sqlite import SqliteSaver

    summaries: List[CheckpointThreadSummary] = []
    with SqliteSaver.from_conn_string(str(db_path)) as checkpointer:
        inspector = build_checkpoint_inspector_graph(checkpointer)
        for thread_id in thread_ids:
            snapshot = inspector.get_state({"configurable": {"thread_id": thread_id}})
            values = dict(snapshot.values or {})
            if not values.get("topic"):
                continue
            metadata = snapshot.metadata or {}
            evidence_records = values.get("evidence") or []
            report = str(values.get("report") or "")
            verification_message = str(values.get("verification_message") or "")
            pending_nodes = tuple(str(node) for node in (snapshot.next or ()))
            completed = (not pending_nodes) and bool(report and verification_message)
            summaries.append(
                CheckpointThreadSummary(
                    thread_id=thread_id,
                    updated_at=str(snapshot.created_at or ""),
                    topic=str(values.get("topic") or ""),
                    step=int(metadata.get("step") or 0),
                    evidence_count=len(evidence_records),
                    reflection_rounds=int(values.get("reflection_rounds") or 0),
                    parallel_worker_runs=len(values.get("worker_outputs") or []),
                    citation_gate_passed=bool(values.get("citation_gate_passed", False)),
                    report_length=len(report),
                    completed=completed,
                    pending_nodes=pending_nodes,
                    source_counts=_count_source_types(evidence_records),
                )
            )
    return summaries


def load_checkpoint_detail(
    workspace_root: Path,
    thread_id: str,
    checkpoint_db: str = ".deep_research/checkpoints.sqlite",
) -> CheckpointDetail:
    """读取指定线程 ID 的完整研究状态、证据列表与多轮反思树。"""
    resolved_thread_id = thread_id.strip()
    if not resolved_thread_id:
        raise ValueError("thread_id 不能为空。")
    db_path = _resolve_existing_db(workspace_root, checkpoint_db)
    if not db_path.is_file():
        raise FileNotFoundError(f"找不到 SQLite 检查点文件：{db_path}")

    from langgraph.checkpoint.sqlite import SqliteSaver

    with SqliteSaver.from_conn_string(str(db_path)) as checkpointer:
        all_tuples = list(
            checkpointer.list({"configurable": {"thread_id": resolved_thread_id}})
        )
        inspector = build_checkpoint_inspector_graph(checkpointer)
        snapshot = inspector.get_state(
            {"configurable": {"thread_id": resolved_thread_id}}
        )
    parent_tuples = [
        item
        for item in reversed(all_tuples)
        if not (item.config.get("configurable") or {}).get("checkpoint_ns")
    ]
    if not parent_tuples:
        raise ValueError(f"在 {db_path} 中找不到线程 ID 为 {resolved_thread_id!r} 的检查点记录。")

    latest = parent_tuples[-1]
    checkpoint = latest.checkpoint or {}
    values = checkpoint.get("channel_values") or {}
    evidence_records = values.get("evidence") or []
    evidence = tuple(record_to_evidence(record) for record in evidence_records)
    report = str(values.get("report") or "")
    verification_message = str(values.get("verification_message") or "")
    pending_nodes = tuple(str(node) for node in (snapshot.next or ()))
    completed = (not pending_nodes) and bool(report and verification_message)

    return CheckpointDetail(
        thread_id=resolved_thread_id,
        checkpoint_db=str(db_path),
        checkpoint_count=len(parent_tuples),
        updated_at=str(checkpoint.get("ts") or ""),
        topic=str(values.get("topic") or ""),
        sub_queries=tuple(str(x) for x in (values.get("sub_queries") or ())),
        evidence=evidence,
        source_counts=_count_source_types(evidence_records),
        conflicts=tuple(str(x) for x in (values.get("conflicts") or ())),
        unresolved_gaps=tuple(str(x) for x in (values.get("unresolved_gaps") or ())),
        reflection_rounds=int(values.get("reflection_rounds") or 0),
        parallel_worker_runs=len(values.get("worker_outputs") or []),
        report=report,
        context_evidence_ids=tuple(str(x) for x in (values.get("context_evidence_ids") or ())),
        synthesis_tokens=int(values.get("synthesis_tokens") or 0),
        citation_gate_passed=bool(values.get("citation_gate_passed", False)),
        cited_source_ids=tuple(str(x) for x in (values.get("cited_source_ids") or ())),
        unverified_source_ids=tuple(str(x) for x in (values.get("unverified_source_ids") or ())),
        verification_message=verification_message,
        completed=completed,
        pending_queries=tuple(str(x) for x in (values.get("pending_queries") or ())),
        reflection_tree=_build_reflection_tree(parent_tuples),
        pending_nodes=pending_nodes,
    )
