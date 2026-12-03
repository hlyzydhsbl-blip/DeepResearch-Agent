import hashlib
import os
import re
import shutil
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from deep_research.checkpoints import (
    CheckpointDetail,
    CheckpointThreadSummary,
    ReflectionRoundView,
    list_checkpoint_threads,
    load_checkpoint_detail,
)
from deep_research.config import PROJECT_ROOT, load_local_env, resolve_llm_connection
from deep_research.graph import ResearchRuntime, WorkflowResult, run_research_workflow
from deep_research.ollama import OllamaChatClient
from deep_research.retrievers import (
    DuckDuckGoSearch,
    Evidence,
    HybridRetriever,
    TavilySearch,
    WebSearch,
    _safe_path,
)
from deep_research.verifier import CITATION_PATTERN

SUPPORTED_UPLOAD_SUFFIXES = frozenset({".pdf", ".md", ".markdown", ".txt", ".csv"})


def extract_ordered_citations(report: str) -> List[str]:
    """按报告正文中的首次出现顺序提取去重后的来源引用 ID。"""
    seen = set()
    ordered: List[str] = []
    for source_id in CITATION_PATTERN.findall(report or ""):
        if source_id not in seen:
            seen.add(source_id)
            ordered.append(source_id)
    return ordered


def highlight_citations_markdown(report: str, verified_ids: Sequence[str]) -> str:
    """将报告中的 [DOC-...]/[WEB-...]/[SQL-...] 标记高亮渲染为醒目徽章。"""
    verified_set = set(verified_ids)

    def _replace(match: Any) -> str:
        source_id = match.group(1)
        if source_id in verified_set:
            return f"**`[{source_id}]`**"
        return f"~~`[{source_id}]`~~ *(未核验)*"

    return CITATION_PATTERN.sub(_replace, report or "")


def filter_evidence_items(
    evidence: Sequence[Evidence],
    source_type: str = "全部",
    keyword: str = "",
    cited_only: bool = False,
    cited_ids: Sequence[str] = (),
) -> List[Evidence]:
    """按来源类型、关键词与引用状态筛选来源卡片列表。"""
    normalized_type = source_type.strip().lower()
    normalized_keyword = keyword.strip().lower()
    cited_set = set(cited_ids)

    filtered: List[Evidence] = []
    for item in evidence:
        if normalized_type not in ("全部", "all", "") and item.source_type.lower() != normalized_type:
            continue
        if cited_only and item.source_id not in cited_set:
            continue
        if normalized_keyword:
            haystack = "\n".join((item.source_id, item.title, item.content, item.url)).lower()
            if normalized_keyword not in haystack:
                continue
        filtered.append(item)
    return filtered


def format_stream_event_line(node_name: str, update: Dict[str, Any]) -> str:
    """将 LangGraph 流式节点更新事件格式化为简洁中文日志行。"""
    if node_name == "init":
        return f"🆔 会话线程已创建：`{update.get('thread_id', '')}`"
    if node_name == "resume":
        if update.get("completed"):
            return f"♻️ 已从 SQLite 检查点直接读取完整线程：`{update.get('thread_id', '')}`"
        return f"▶️ 正在从线程 `{update.get('thread_id', '')}` 断点续跑：{update.get('pending_nodes', [])}"
    if node_name == "plan":
        queries = update.get("sub_queries") or []
        return f"🧭 研究规划完成：已拆分为 {len(queries)} 个子问题"
    if node_name == "research_worker":
        lines: List[str] = []
        for batch in update.get("worker_outputs") or []:
            lines.append(
                f"⚡ 并行子图（第 {int(batch.get('round_index', 0)) + 1} 轮 · "
                f"子问题#{int(batch.get('query_index', 0)) + 1} · "
                f"{batch.get('thread_name', '')}）：`{batch.get('sub_query', '')}` "
                f"→ 命中 {len(batch.get('evidence') or [])} 条"
            )
        return "\n".join(lines) if lines else "⚡ 并行子图执行完成"
    if node_name == "merge_evidence":
        return f"🔗 确定性合并完成：去重后共有 {len(update.get('evidence') or [])} 条可追溯来源"
    if node_name == "review_evidence":
        conflicts = update.get("conflicts") or []
        gaps = update.get("unresolved_gaps") or []
        pending = update.get("pending_queries") or []
        return (
            f"🔍 冲突与缺口审查（第 {update.get('reflection_rounds', 0)} 轮）："
            f"冲突 {len(conflicts)} 项，缺口 {len(gaps)} 项，下一轮并行补证 {len(pending)} 项"
        )
    if node_name == "synthesize":
        return f"✍️ 报告综合完成（输入约 {update.get('synthesis_tokens', 0)} token）"
    if node_name == "verify":
        status_text = "通过" if update.get("citation_gate_passed") else "未通过"
        return f"🛡️ 引用门禁核验{status_text}：{update.get('verification_message', '')}"
    return f"• 节点 `{node_name}` 已更新"


def detail_to_view_state(detail: CheckpointDetail) -> Dict[str, Any]:
    """将检查点详情对象转换为 Streamlit 界面统一渲染的视图状态字典。"""
    return {
        "thread_id": detail.thread_id,
        "checkpoint_db": detail.checkpoint_db,
        "checkpoint_count": detail.checkpoint_count,
        "updated_at": detail.updated_at,
        "topic": detail.topic,
        "sub_queries": list(detail.sub_queries),
        "evidence": list(detail.evidence),
        "source_counts": dict(detail.source_counts),
        "conflicts": list(detail.conflicts),
        "unresolved_gaps": list(detail.unresolved_gaps),
        "reflection_rounds": detail.reflection_rounds,
        "parallel_worker_runs": detail.parallel_worker_runs,
        "report": detail.report,
        "context_evidence_ids": list(detail.context_evidence_ids),
        "synthesis_tokens": detail.synthesis_tokens,
        "citation_gate_passed": detail.citation_gate_passed,
        "cited_source_ids": list(detail.cited_source_ids),
        "unverified_source_ids": list(detail.unverified_source_ids),
        "verification_message": detail.verification_message,
        "completed": detail.completed,
        "pending_nodes": list(detail.pending_nodes),
        "pending_queries": list(detail.pending_queries),
        "reflection_tree": [asdict(node) for node in detail.reflection_tree],
    }


def workflow_result_to_view_state(
    result: WorkflowResult,
    workspace_root: Path,
) -> Dict[str, Any]:
    """将实时执行结果统一转为含完整反思树的视图状态字典。"""
    if result.checkpoint_db != ":memory:":
        try:
            detail = load_checkpoint_detail(
                workspace_root,
                thread_id=result.thread_id,
                checkpoint_db=result.checkpoint_db,
            )
            return detail_to_view_state(detail)
        except (OSError, ValueError):
            pass

    source_counts = {
        source_type: sum(1 for item in result.evidence if item.source_type == source_type)
        for source_type in ("web", "local", "sql")
    }
    fallback_round = ReflectionRoundView(
        round_index=0,
        queries=result.sub_queries,
        workers=(),
        conflicts=result.conflicts,
        unresolved_gaps=result.unresolved_gaps,
        follow_up_queries=(),
    )
    return {
        "thread_id": result.thread_id,
        "checkpoint_db": result.checkpoint_db,
        "checkpoint_count": result.checkpoint_count,
        "updated_at": "",
        "topic": result.topic,
        "sub_queries": list(result.sub_queries),
        "evidence": list(result.evidence),
        "source_counts": source_counts,
        "conflicts": list(result.conflicts),
        "unresolved_gaps": list(result.unresolved_gaps),
        "reflection_rounds": result.reflection_rounds,
        "parallel_worker_runs": result.parallel_worker_runs,
        "report": result.report,
        "context_evidence_ids": list(result.context_evidence_ids),
        "synthesis_tokens": result.synthesis_tokens,
        "citation_gate_passed": result.citation_gate_passed,
        "cited_source_ids": list(result.cited_source_ids),
        "unverified_source_ids": list(result.unverified_source_ids),
        "verification_message": result.verification_message,
        "completed": bool(result.report and result.verification_message),
        "pending_nodes": [],
        "pending_queries": [],
        "reflection_tree": [asdict(fallback_round)],
    }


def sanitize_upload_filename(filename: str) -> str:
    """校验上传文件名及扩展名并过滤非法路径字符，防止路径穿越。"""
    raw_name = Path(filename.replace("\\", "/")).name.strip()
    if not raw_name:
        raise ValueError("上传文件名不能为空。")
    suffix = Path(raw_name).suffix.lower()
    if suffix not in SUPPORTED_UPLOAD_SUFFIXES:
        raise ValueError(
            f"不支持的文件类型：{raw_name}（仅支持 PDF、Markdown、TXT、CSV）。"
        )
    safe_stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", Path(raw_name).stem).strip(". ")
    if not safe_stem:
        safe_stem = "upload"
    return f"{safe_stem}{suffix}"


def _cleanup_session_children(
    session_dir: Path,
    *,
    keep_name: str = "",
) -> None:
    """尽力清理会话上传目录下的过期子项；遇 Windows 瞬时文件锁时跳过而不阻塞当前批次。"""
    if not session_dir.exists():
        return
    for child in list(session_dir.iterdir()):
        if keep_name and child.name == keep_name:
            continue
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
        else:
            try:
                child.unlink()
            except OSError:
                pass


def save_uploaded_sources(
    workspace_root: Path,
    upload_session_id: str,
    files: Sequence[Tuple[str, bytes]],
    max_file_bytes: int = 20 * 1024 * 1024,
) -> Dict[str, Any]:
    """将上传的文档和 CSV 按内容指纹隔离落盘，兼顾幂等重用与 Windows 文件锁容错。"""
    if max_file_bytes < 1:
        raise ValueError("单文件大小上限必须大于 0。")
    root = Path(workspace_root).resolve()
    safe_session = re.sub(r"[^0-9A-Za-z_-]+", "", upload_session_id.strip()) or "default"
    session_dir = _safe_path(root, f".deep_research/uploads/{safe_session}")

    if not files:
        _cleanup_session_children(session_dir)
        return {"doc_dir": "", "doc_files": [], "csv_files": []}

    prepared: List[Tuple[bool, str, bytes]] = []
    used_doc_names = set()
    used_csv_names = set()
    digest = hashlib.sha256()

    for original_name, payload in files:
        safe_name = sanitize_upload_filename(original_name)
        if len(payload) > max_file_bytes:
            limit_mb = max_file_bytes / (1024 * 1024)
            raise ValueError(
                f"文件 {safe_name} 体积超过限制（最大 {limit_mb:.1f} MB）。"
            )
        is_csv = safe_name.endswith(".csv")
        used_names = used_csv_names if is_csv else used_doc_names
        final_name = safe_name
        if final_name in used_names:
            stem = Path(safe_name).stem
            suffix = Path(safe_name).suffix
            index = 2
            while f"{stem}_{index}{suffix}" in used_names:
                index += 1
            final_name = f"{stem}_{index}{suffix}"
        used_names.add(final_name)
        digest.update(f"{'csv' if is_csv else 'doc'}:{final_name}:".encode("utf-8"))
        digest.update(hashlib.sha256(payload).hexdigest().encode("ascii"))
        digest.update(b"\n")
        prepared.append((is_csv, final_name, payload))
  
    batch_hash = digest.hexdigest()[:12]
    _cleanup_session_children(session_dir, keep_name=batch_hash)

    batch_dir = _safe_path(root, f".deep_research/uploads/{safe_session}/{batch_hash}")
    docs_dir = _safe_path(
        root,
        f".deep_research/uploads/{safe_session}/{batch_hash}/docs",
    )
    tables_dir = _safe_path(
        root,
        f".deep_research/uploads/{safe_session}/{batch_hash}/tables",
    )

    doc_files: List[str] = []
    csv_files: List[str] = []
    for is_csv, final_name, payload in prepared:
        target_dir = tables_dir if is_csv else docs_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / final_name
        if not target_path.is_file() or target_path.stat().st_size != len(payload):
            target_path.write_bytes(payload)
        relative_posix = target_path.resolve().relative_to(root).as_posix()
        if is_csv:
            csv_files.append(relative_posix)
        else:
            doc_files.append(relative_posix)

    doc_dir_posix = (
        docs_dir.resolve().relative_to(root).as_posix() if doc_files else ""
    )
    return {
        "doc_dir": doc_dir_posix,
        "doc_files": doc_files,
        "csv_files": csv_files,
    }


def build_dynamic_retriever(
    workspace_root: Path,
    *,
    web_search: WebSearch,
    use_default_demo_sources: bool = True,
    uploaded_doc_dir: str = "",
    uploaded_csv_files: Sequence[str] = (),
) -> HybridRetriever:
    """根据用户开关与上传资料动态构建 HybridRetriever，支持关闭内置示例库。"""
    normalized_doc_dir = uploaded_doc_dir.strip()
    csv_list = tuple(str(path).strip() for path in uploaded_csv_files if str(path).strip())
    if use_default_demo_sources:
        return HybridRetriever(
            workspace_root=workspace_root,
            web_search=web_search,
            extra_local_dirs=(normalized_doc_dir,) if normalized_doc_dir else (),
            extra_csv_paths=csv_list,
        )
    return HybridRetriever(
        workspace_root=workspace_root,
        corpus_file=None,
        local_dir=normalized_doc_dir or None,
        db_snapshot=None,
        web_search=web_search,
        extra_csv_paths=csv_list,
    )


def _build_web_search(web_provider: str) -> WebSearch:
    if web_provider == "duckduckgo":
        return DuckDuckGoSearch()
    api_key = os.environ.get("TAVILY_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "未设置环境变量 TAVILY_API_KEY；请在 .env 中配置后重试，或切换为 duckduckgo。"
        )
    return TavilySearch(api_key)


def _render_evidence_card(
    st_module: Any,
    item: Evidence,
    is_cited: bool,
    *,
    key_prefix: str,
) -> None:
    badge = "已引用" if is_cited else "未在正文引用"
    st_module.markdown(f"**来源编号**：`{item.source_id}` · **类型**：`{item.source_type}` · **{badge}**")
    if item.url:
        st_module.markdown(f"**链接**：[{item.url}]({item.url})")
    st_module.text_area(
        "证据正文",
        value=item.content,
        height=180,
        disabled=True,
        key=f"{key_prefix}_{item.source_id}",
        label_visibility="collapsed",
    )


def _execute_workflow_with_ui(
    st_module: Any,
    query: str,
    provider: str,
    model: str,
    web_provider: str,
    mock: bool,
    context_budget: int,
    max_reflections: int,
    max_concurrency: int,
    thread_id: str,
    resume: bool,
    checkpoint_db: str,
    base_url: str = "",
    api_key_env: str = "",
    use_default_demo_sources: bool = True,
    uploaded_doc_dir: str = "",
    uploaded_csv_files: Sequence[str] = (),
) -> Dict[str, Any]:
    connection = None
    ollama_client = None
    if not mock:
        connection = resolve_llm_connection(
            provider,
            base_url=base_url,
            api_key_env=api_key_env,
        )
        if provider == "local":
            ollama_client = OllamaChatClient(
                base_url=connection[0],
                model=model,
                num_ctx=max(16384, context_budget + 2048),
                num_predict=2048,
            )

    retriever = build_dynamic_retriever(
        PROJECT_ROOT,
        web_search=_build_web_search(web_provider),
        use_default_demo_sources=use_default_demo_sources,
        uploaded_doc_dir=uploaded_doc_dir,
        uploaded_csv_files=uploaded_csv_files,
    )
    runtime = ResearchRuntime(
        retriever=retriever,
        provider=provider,
        model=model,
        connection=connection,
        ollama_client=ollama_client,
        mock=mock,
        max_results=5,
        web_results=3,
        context_budget=context_budget,
        max_reflections=max_reflections,
        require_all_sources=False,
    )

    progress_lines: List[str] = []
    with st_module.status("正在运行 LangGraph Map-Reduce 并行研究...", expanded=True) as status_box:
        log_placeholder = st_module.empty()

        def _on_update(node_name: str, update: Dict[str, Any]) -> None:
            line = format_stream_event_line(node_name, update)
            if line:
                progress_lines.append(line)
                log_placeholder.markdown("\n\n".join(progress_lines))

        result = run_research_workflow(
            query=query,
            runtime=runtime,
            workspace_root=PROJECT_ROOT,
            checkpoint_db=checkpoint_db,
            thread_id=thread_id,
            resume=resume,
            on_update=_on_update,
            max_concurrency=max_concurrency or None,
        )
        status_label = (
            f"研究完成（线程 `{result.thread_id}` · 引用门禁"
            + ("通过" if result.citation_gate_passed else "拦截")
            + "）"
        )
        status_box.update(
            label=status_label,
            state="complete" if result.citation_gate_passed else "error",
            expanded=False,
        )
    view_state = workflow_result_to_view_state(result, PROJECT_ROOT)
    view_state["progress_lines"] = progress_lines
    return view_state


def _render_sidebar(st_module: Any, checkpoint_db: str) -> Dict[str, Any]:
    with st_module.sidebar:
        st_module.header("运行参数设置")
        provider_options = ("local", "server", "api")
        default_provider = (os.environ.get("LLM_PROVIDER") or "local").lower()
        provider_index = (
            provider_options.index(default_provider)
            if default_provider in provider_options
            else 0
        )
        provider = st_module.selectbox(
            "模型后端",
            options=provider_options,
            index=provider_index,
        )
        fallback_models = {
            "local": "qwen3.5:9b",
            "server": "qwen3.8:27b",
            "api": "deepseek-chat",
        }
        default_model = (
            os.environ.get("LLM_MODEL")
            if provider == default_provider and os.environ.get("LLM_MODEL")
            else fallback_models[provider]
        )
        model = st_module.text_input(
            "模型名称",
            value=default_model,
            key=f"model_name_{provider}",
        )
        api_key_env = ""
        if provider == "api":
            api_key_env = st_module.text_input(
                "API 密钥环境变量名",
                value=os.environ.get("API_KEY_ENV") or "OPENAI_API_KEY",
                key="api_key_env_input",
            ).strip()
        base_url = ""
        if provider in ("server", "api"):
            default_base_url = (
                os.environ.get("SERVER_LLM_BASE_URL", "")
                if provider == "server"
                else os.environ.get("API_BASE_URL", "")
            )
            base_url = st_module.text_input(
                "接口地址（Base URL，可选）",
                value=default_base_url,
                key=f"base_url_{provider}",
            ).strip()
        web_provider = st_module.selectbox(
            "网页搜索服务",
            options=("tavily", "duckduckgo"),
            index=0,
        )
        mock = st_module.checkbox("仅模拟报告生成（仍真实检索）", value=False)
        context_budget = int(
            st_module.number_input(
                "上下文 Token 预算",
                min_value=512,
                max_value=32768,
                value=8192,
                step=512,
            )
        )
        max_reflections = int(
            st_module.slider("最多反思深挖轮数", min_value=0, max_value=4, value=2)
        )
        max_concurrency = int(
            st_module.number_input(
                "最大并发节点数（0 为不限）",
                min_value=0,
                max_value=8,
                value=0,
                step=1,
            )
        )
        custom_thread_id = st_module.text_input(
            "指定线程 ID（可选，留空自动生成）",
            value="",
        )

        st_module.divider()
        st_module.header("自定义数据源")
        if "upload_session_id" not in st_module.session_state:
            st_module.session_state["upload_session_id"] = f"ui-{uuid.uuid4().hex[:10]}"
        use_default_demo_sources = st_module.checkbox(
            "启用内置示例库（demo_research）",
            value=True,
            help="取消勾选后将不再读取仓库内置示例语料与示例 SQL，仅使用你上传的资料和网页检索。",
        )

        uploaded_files = st_module.file_uploader(
            "上传本地研究资料（PDF / Markdown / TXT / CSV）",
            type=["pdf", "md", "markdown", "txt", "csv"],
            accept_multiple_files=True,
        )
        upload_state: Dict[str, Any] = {"doc_dir": "", "doc_files": [], "csv_files": []}
        try:
            raw_files = [
                (uploaded.name, uploaded.getvalue())
                for uploaded in (uploaded_files or ())
            ]
            upload_state = save_uploaded_sources(
                PROJECT_ROOT,
                str(st_module.session_state["upload_session_id"]),
                raw_files,
            )
            if upload_state["doc_files"] or upload_state["csv_files"]:
                st_module.caption(
                    f"已挂载自定义资料：文档 {len(upload_state['doc_files'])} 份，"
                    f"CSV 表格 {len(upload_state['csv_files'])} 份"
                )
        except (OSError, PermissionError, ValueError) as error:
            st_module.error(f"上传资料处理失败：{error}")

        st_module.divider()
        st_module.header("SQLite 历史研究会话")
        threads: List[CheckpointThreadSummary] = list_checkpoint_threads(
            PROJECT_ROOT,
            checkpoint_db=checkpoint_db,
            limit=20,
        )
        if not threads:
            st_module.caption("暂无检查点记录，运行一次研究后会自动落盘。")
        for summary in threads:
            status_icon = "✅" if summary.completed else "⏸️"
            label = f"{status_icon} {summary.topic[:18]} · {summary.thread_id[-8:]}"
            pending_line = (
                f"\n待执行节点：{', '.join(summary.pending_nodes)}"
                if (not summary.completed and summary.pending_nodes)
                else ""
            )
            help_text = (
                f"线程：{summary.thread_id}\n"
                f"来源：web={summary.source_counts.get('web', 0)}, "
                f"local={summary.source_counts.get('local', 0)}, "
                f"sql={summary.source_counts.get('sql', 0)}\n"
                f"更新时间：{summary.updated_at}"
                f"{pending_line}"
            )
            if st_module.button(
                label,
                key=f"load_thread_{summary.thread_id}",
                help=help_text,
                use_container_width=True,
            ):
                detail = load_checkpoint_detail(
                    PROJECT_ROOT,
                    thread_id=summary.thread_id,
                    checkpoint_db=checkpoint_db,
                )
                st_module.session_state["active_view"] = detail_to_view_state(detail)
                st_module.session_state["selected_source_id"] = ""

    return {
        "provider": provider,
        "model": model.strip(),
        "base_url": base_url,
        "api_key_env": api_key_env,
        "web_provider": web_provider,
        "mock": mock,
        "context_budget": context_budget,
        "max_reflections": max_reflections,
        "max_concurrency": max_concurrency,
        "thread_id": custom_thread_id.strip(),
        "use_default_demo_sources": use_default_demo_sources,
        "uploaded_doc_dir": str(upload_state["doc_dir"]),
        "uploaded_csv_files": list(upload_state["csv_files"]),
    }


def _render_report_tab(st_module: Any, view: Dict[str, Any]) -> None:
    evidence_map = {item.source_id: item for item in view["evidence"]}
    cited_set = set(view["cited_source_ids"])

    if view["report"]:
        if view["citation_gate_passed"]:
            st_module.success(view["verification_message"])
        else:
            st_module.error(view["verification_message"] or "尚未完成引用核验。")
        st_module.markdown(highlight_citations_markdown(view["report"], view["cited_source_ids"]))
    elif not view["completed"]:
        st_module.info(
            "该会话在执行中途中断，尚未生成最终报告。可点击上方「从断点继续当前会话」完成后续节点。"
        )
    else:
        st_module.warning("当前会话没有可展示的报告内容。")

    ordered_citations = extract_ordered_citations(view["report"])
    if not ordered_citations:
        ordered_citations = list(dict.fromkeys(item.source_id for item in view["evidence"]))

    if ordered_citations:
        st_module.subheader("点击来源编号查看证据卡片")
        columns_per_row = 4
        for offset in range(0, len(ordered_citations), columns_per_row):
            cols = st_module.columns(columns_per_row)
            for col_idx, (col, source_id) in enumerate(
                zip(cols, ordered_citations[offset : offset + columns_per_row])
            ):
                tag = "✅" if source_id in cited_set else "📄"
                if col.button(
                    f"{tag} [{source_id}]",
                    key=f"cite_jump_{view['thread_id']}_{offset + col_idx}_{source_id}",
                    use_container_width=True,
                ):
                    st_module.session_state["selected_source_id"] = source_id

    selected_id = st_module.session_state.get("selected_source_id", "")
    if selected_id and selected_id in evidence_map:
        selected_item = evidence_map[selected_id]
        with st_module.container(border=True):
            st_module.markdown(f"#### 🎯 当前聚焦来源：[{selected_item.source_id}] {selected_item.title}")
            _render_evidence_card(
                st_module,
                selected_item,
                selected_item.source_id in cited_set,
                key_prefix=f"report_focus_{view['thread_id']}",
            )


def _render_reflection_tree_tab(st_module: Any, view: Dict[str, Any]) -> None:
    st_module.markdown("**初始规划子问题：**")
    for index, sub_query in enumerate(view["sub_queries"], start=1):
        st_module.markdown(f"{index}. {sub_query}")

    tree = view.get("reflection_tree") or []
    if not tree:
        st_module.info("暂无反思树节点记录。")
        return

    for node in tree:
        round_num = int(node.get("round_index", 0)) + 1
        workers = node.get("workers") or []
        conflicts = node.get("conflicts") or []
        gaps = node.get("unresolved_gaps") or []
        follow_ups = node.get("follow_up_queries") or []
        header = (
            f"第 {round_num} 轮 · 子图执行 {len(workers)} 次 · "
            f"检出冲突 {len(conflicts)} 项 · 缺口 {len(gaps)} 项"
        )
        with st_module.expander(header, expanded=True):
            for worker in workers:
                ids_preview = " ".join(f"`[{sid}]`" for sid in worker.get("evidence_ids", []))
                st_module.markdown(
                    f"- **子问题 #{int(worker.get('query_index', 0)) + 1}**"
                    f"（`{worker.get('thread_name', '')}`）：{worker.get('sub_query', '')} "
                    f"— 命中 {worker.get('evidence_count', 0)} 条 {ids_preview}"
                )
            if conflicts:
                st_module.warning("本轮检出跨来源冲突：\n" + "\n".join(f"- {c}" for c in conflicts))
            if gaps:
                st_module.info("本轮识别证据缺口：\n" + "\n".join(f"- {g}" for g in gaps))
            if follow_ups:
                st_module.markdown(
                    "**派发至下一轮的并行补证检索词：**\n"
                    + "\n".join(f"- `{q}`" for q in follow_ups)
                )


def _render_sources_tab(st_module: Any, view: Dict[str, Any]) -> None:
    col1, col2, col3 = st_module.columns([1, 2, 1])
    source_type = col1.selectbox(
        "来源类型",
        options=("全部", "local", "web", "sql"),
        key=f"sources_filter_type_{view['thread_id']}",
    )
    keyword = col2.text_input(
        "按编号、标题或正文过滤",
        value="",
        key=f"sources_filter_keyword_{view['thread_id']}",
    )
    cited_only = col3.checkbox(
        "仅看报告已引用",
        value=False,
        key=f"sources_filter_cited_{view['thread_id']}",
    )

    filtered = filter_evidence_items(
        view["evidence"],
        source_type=source_type,
        keyword=keyword,
        cited_only=cited_only,
        cited_ids=view["cited_source_ids"],
    )
    st_module.caption(f"共展示 {len(filtered)} / {len(view['evidence'])} 条可追溯来源。")
    selected_id = st_module.session_state.get("selected_source_id", "")
    cited_set = set(view["cited_source_ids"])

    for index, item in enumerate(filtered):
        is_focused = item.source_id == selected_id
        prefix = "🎯 " if is_focused else ("✅ " if item.source_id in cited_set else "")
        title = f"{prefix}[{item.source_id}] ({item.source_type}) {item.title}"
        with st_module.expander(title, expanded=is_focused):
            _render_evidence_card(
                st_module,
                item,
                item.source_id in cited_set,
                key_prefix=f"sources_list_{view['thread_id']}_{index}",
            )


def render_app() -> None:
    """渲染 DeepResearch-Agent Streamlit 研究工作台主界面。"""
    import streamlit as st

    load_local_env()
    st.set_page_config(
        page_title="DeepResearch-Agent 研究工作台",
        page_icon="🔬",
        layout="wide",
    )
    st.title("🔬 DeepResearch-Agent 研究工作台")
    st.caption("LangGraph Map-Reduce 并行子图 · 多源混合检索 · SQLite 持久化检查点 · 确定性引用门禁")

    checkpoint_db = ".deep_research/checkpoints.sqlite"
    if "active_view" not in st.session_state:
        st.session_state["active_view"] = None
    if "selected_source_id" not in st.session_state:
        st.session_state["selected_source_id"] = ""

    config = _render_sidebar(st, checkpoint_db)

    query_input = st.text_area(
        "研究问题",
        value=(
            st.session_state["active_view"]["topic"]
            if st.session_state["active_view"]
            else "比较 qwen3.5:9b 与 qwen3.8:27b 的性能、显存需求和部署限制，并给出 12GB 显卡建议"
        ),
        height=88,
    )
    btn_col1, btn_col2 = st.columns([1, 1])
    start_clicked = btn_col1.button("🚀 开始深度研究", type="primary", use_container_width=True)
    active_view = st.session_state.get("active_view")
    can_resume = bool(active_view and not active_view.get("completed"))
    resume_clicked = btn_col2.button(
        "▶️ 从断点继续当前会话",
        disabled=not can_resume,
        use_container_width=True,
    )

    if start_clicked:
        try:
            st.session_state["selected_source_id"] = ""
            st.session_state["active_view"] = _execute_workflow_with_ui(
                st_module=st,
                query=query_input,
                provider=config["provider"],
                model=config["model"],
                web_provider=config["web_provider"],
                mock=config["mock"],
                context_budget=config["context_budget"],
                max_reflections=config["max_reflections"],
                max_concurrency=config["max_concurrency"],
                thread_id=config["thread_id"],
                resume=False,
                checkpoint_db=checkpoint_db,
                base_url=config["base_url"],
                api_key_env=config["api_key_env"],
                use_default_demo_sources=config["use_default_demo_sources"],
                uploaded_doc_dir=config["uploaded_doc_dir"],
                uploaded_csv_files=config["uploaded_csv_files"],
            )
            st.rerun()
        except (OSError, PermissionError, ValueError, RuntimeError) as error:
            st.error(f"研究执行失败：{error}")

    if resume_clicked and active_view:
        try:
            st.session_state["active_view"] = _execute_workflow_with_ui(
                st_module=st,
                query="",
                provider=config["provider"],
                model=config["model"],
                web_provider=config["web_provider"],
                mock=config["mock"],
                context_budget=config["context_budget"],
                max_reflections=config["max_reflections"],
                max_concurrency=config["max_concurrency"],
                thread_id=active_view["thread_id"],
                resume=True,
                checkpoint_db=checkpoint_db,
                base_url=config["base_url"],
                api_key_env=config["api_key_env"],
                use_default_demo_sources=config["use_default_demo_sources"],
                uploaded_doc_dir=config["uploaded_doc_dir"],
                uploaded_csv_files=config["uploaded_csv_files"],
            )
            st.rerun()
        except (OSError, PermissionError, ValueError, RuntimeError) as error:
            st.error(f"断点续跑失败：{error}")

    active_view = st.session_state.get("active_view")
    if not active_view:
        st.info("输入研究问题点击「开始深度研究」，或在左侧边栏点选历史检查点会话即可查看结果。")
        return

    st.caption(
        f"当前线程：`{active_view['thread_id']}` · 检查点库：`{active_view['checkpoint_db']}` · "
        f"状态：{'已完成 ✅' if active_view['completed'] else '执行中/中断 ⏸️'}"
    )
    if active_view.get("progress_lines"):
        with st.expander("本次运行节点流式轨迹", expanded=False):
            st.markdown("\n\n".join(active_view["progress_lines"]))

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("引用门禁", "通过" if active_view["citation_gate_passed"] else "未通过")
    counts = active_view["source_counts"]
    m2.metric(
        "去重来源数",
        f"{len(active_view['evidence'])}",
        f"W:{counts.get('web', 0)} L:{counts.get('local', 0)} S:{counts.get('sql', 0)}",
    )
    m3.metric("已核验引用", len(active_view["cited_source_ids"]))
    m4.metric("并行子图次数", active_view["parallel_worker_runs"])
    m5.metric("检查点历史数", active_view["checkpoint_count"])

    tab_report, tab_tree, tab_sources = st.tabs(
        ["📄 研究报告与引用跳转", "🌳 反思树与冲突审查", "🗂️ 来源卡片库"]
    )
    with tab_report:
        _render_report_tab(st, active_view)
    with tab_tree:
        _render_reflection_tree_tab(st, active_view)
    with tab_sources:
        _render_sources_tab(st, active_view)


if __name__ == "__main__":
     render_app()
