import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from mcp.server.mcpserver import MCPServer

from deep_research.checkpoints import list_checkpoint_threads, load_checkpoint_detail
from deep_research.config import PROJECT_ROOT, load_local_env, resolve_llm_connection
from deep_research.graph import ResearchRuntime, evidence_to_record, run_research_workflow
from deep_research.ollama import OllamaChatClient
from deep_research.retrievers import (
    DuckDuckGoSearch,
    HybridRetriever,
    SQLiteRetriever,
    TavilySearch,
    WebSearch,
)


def _create_web_search(web_provider: str) -> WebSearch:
    normalized = web_provider.strip().lower()
    if normalized == "duckduckgo":
        return DuckDuckGoSearch()
    if normalized != "tavily":
        raise ValueError(f"不支持的网页搜索服务：{web_provider}（可选 tavily 或 duckduckgo）。")
    api_key = os.environ.get("TAVILY_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "未设置环境变量 TAVILY_API_KEY；请在 .env 或系统环境中配置后再使用 Tavily 搜索。"
        )
    return TavilySearch(api_key)


def create_mcp_server(workspace_root: Path = PROJECT_ROOT) -> MCPServer:
    """创建绑定到指定工作区的 DeepResearch-Agent 官方 MCP 服务实例。"""
    resolved_root = Path(workspace_root).resolve()
    load_local_env(resolved_root / ".env")
    load_local_env()

    server = MCPServer(
        name="DeepResearch-Agent",
        instructions=(
            "提供本地文档检索、网页 API 检索、只读 SQLite 基准查询、"
            "LangGraph 检查点回放以及端到端深度研究工具。"
        ),
    )

    @server.tool()
    def search_local_knowledge(
        query: str,
        max_results: int = 5,
        corpus_file: str = "demo_research/knowledge_corpus.jsonl",
        local_dir: str = "research_sources",
    ) -> Dict[str, Any]:
        """检索工作区本地 JSONL 语料与 Markdown/PDF 文档，返回带 [DOC-...] 编号的证据。"""
        if not query.strip():
            raise ValueError("本地检索关键词不能为空。")
        retriever = HybridRetriever(
            workspace_root=resolved_root,
            corpus_file=corpus_file,
            local_dir=local_dir,
        )
        items = retriever.search_local(query.strip(), max_results=max_results)
        return {
            "query": query.strip(),
            "count": len(items),
            "results": [evidence_to_record(item) for item in items],
        }

    @server.tool()
    def search_web_sources(
        query: str,
        max_results: int = 3,
        web_provider: str = "tavily",
    ) -> Dict[str, Any]:
        """调用网页检索服务（默认 Tavily 官方 API），返回带 [WEB-...] 编号的公开来源。"""
        if not query.strip():
            raise ValueError("网页检索关键词不能为空。")
        web_search = _create_web_search(web_provider)
        items = web_search.search(query.strip(), max_results=max_results)
        return {
            "query": query.strip(),
            "provider": web_provider.strip().lower(),
            "count": len(items),
            "results": [evidence_to_record(item) for item in items],
        }

    @server.tool()
    def query_benchmark_sql(
        table_name: str = "",
        db_snapshot: str = "demo_research/benchmark_metrics.sql",
    ) -> Dict[str, Any]:
        """以只读模式查询 SQLite 数据库或 SQL 快照中的性能基准表，返回 [SQL-...] 数据。"""
        items = SQLiteRetriever(resolved_root, db_snapshot).search()
        target_table = table_name.strip()
        tables: List[Dict[str, Any]] = []
        for item in items:
            resolved_name = item.title.removeprefix("SQLite 表：")
            if target_table and resolved_name != target_table:
                continue
            tables.append(
                {
                    "source_id": item.source_id,
                    "table_name": resolved_name,
                    "rows": json.loads(item.content),
                }
            )
        if target_table and not tables:
            raise ValueError(f"在数据源 {db_snapshot} 中找不到数据表：{target_table}")
        return {
            "db_snapshot": db_snapshot,
            "table_count": len(tables),
            "tables": tables,
        }

    @server.tool()
    def get_research_checkpoint(
        thread_id: str = "",
        checkpoint_db: str = ".deep_research/checkpoints.sqlite",
        limit: int = 20,
    ) -> Dict[str, Any]:
        """列出 SQLite 检查点中的历史研究线程，或读取指定 thread_id 的完整报告与反思树。"""
        resolved_thread = thread_id.strip()
        if not resolved_thread:
            threads = list_checkpoint_threads(
                resolved_root,
                checkpoint_db=checkpoint_db,
                limit=limit,
            )
            return {
                "mode": "list",
                "count": len(threads),
                "threads": [asdict(item) for item in threads],
            }

        detail = load_checkpoint_detail(
            resolved_root,
            thread_id=resolved_thread,
            checkpoint_db=checkpoint_db,
        )
        return {
            "mode": "detail",
            "thread_id": detail.thread_id,
            "checkpoint_db": detail.checkpoint_db,
            "checkpoint_count": detail.checkpoint_count,
            "updated_at": detail.updated_at,
            "topic": detail.topic,
            "sub_queries": list(detail.sub_queries),
            "completed": detail.completed,
            "pending_nodes": list(detail.pending_nodes),
            "pending_queries": list(detail.pending_queries),
            "source_counts": detail.source_counts,
            "reflection_rounds": detail.reflection_rounds,
            "parallel_worker_runs": detail.parallel_worker_runs,
            "conflicts": list(detail.conflicts),
            "unresolved_gaps": list(detail.unresolved_gaps),
            "reflection_tree": [asdict(node) for node in detail.reflection_tree],
            "report": detail.report,
            "citation_gate_passed": detail.citation_gate_passed,
            "cited_source_ids": list(detail.cited_source_ids),
            "unverified_source_ids": list(detail.unverified_source_ids),
            "verification_message": detail.verification_message,
            "evidence": [evidence_to_record(item) for item in detail.evidence],
        }

    @server.tool()
    def run_deep_research(
        query: str,
        provider: str = "",
        model: str = "",
        base_url: str = "",
        api_key_env: str = "",
        web_provider: str = "tavily",
        max_reflections: int = 1,
        web_results: int = 2,
        max_results: int = 5,
        context_budget: int = 8192,
        max_concurrency: int = 2,
        checkpoint_db: str = ".deep_research/checkpoints.sqlite",
        thread_id: str = "",
        resume: bool = False,
        require_all_sources: bool = False,
        mock: bool = False,
    ) -> Dict[str, Any]:
        """执行完整 LangGraph Map-Reduce 深度研究或从检查点恢复，返回报告、引用核验与 thread_id。"""
        if max_reflections < 0 or web_results < 1 or max_results < 1:
            raise ValueError("检索数量必须大于 0，反思轮数不能小于 0。")
        if context_budget < 256:
            raise ValueError("上下文预算至少为 256。")
        if max_concurrency < 0:
            raise ValueError("最大并发节点数不能小于 0。")

        resolved_provider = (
            provider.strip() or os.environ.get("LLM_PROVIDER") or "local"
        ).lower()
        resolved_model = model.strip() or os.environ.get("LLM_MODEL") or "qwen3.5:9b"

        connection = None
        ollama_client = None
        if not mock:
            connection = resolve_llm_connection(
                resolved_provider,
                base_url=base_url.strip(),
                api_key_env=api_key_env.strip(),
            )
            if resolved_provider == "local":
                ollama_client = OllamaChatClient(
                    base_url=connection[0],
                    model=resolved_model,
                    num_ctx=max(16384, context_budget + 2048),
                    num_predict=2048,
                )

        retriever = HybridRetriever(
            workspace_root=resolved_root,
            web_search=_create_web_search(web_provider),
        )
        runtime = ResearchRuntime(
            retriever=retriever,
            provider=resolved_provider,
            model=resolved_model,
            connection=connection,
            ollama_client=ollama_client,
            mock=mock,
            max_results=max_results,
            web_results=web_results,
            context_budget=context_budget,
            max_reflections=max_reflections,
            require_all_sources=require_all_sources,
        )
        result = run_research_workflow(
            query=query,
            runtime=runtime,
            workspace_root=resolved_root,
            checkpoint_db=checkpoint_db,
            thread_id=thread_id,
            resume=resume,
            on_update=None,
            max_concurrency=max_concurrency or None,
        )
        return {
            "thread_id": result.thread_id,
            "checkpoint_db": result.checkpoint_db,
            "checkpoint_count": result.checkpoint_count,
            "resumed_from_checkpoint": result.resumed_from_checkpoint,
            "topic": result.topic,
            "sub_queries": list(result.sub_queries),
            "parallel_worker_runs": result.parallel_worker_runs,
            "reflection_rounds": result.reflection_rounds,
            "source_counts": {
                source_type: sum(1 for item in result.evidence if item.source_type == source_type)
                for source_type in ("web", "local", "sql")
            },
            "conflicts": list(result.conflicts),
            "unresolved_gaps": list(result.unresolved_gaps),
            "report": result.report,
            "citation_gate_passed": result.citation_gate_passed,
            "cited_source_ids": list(result.cited_source_ids),
            "unverified_source_ids": list(result.unverified_source_ids),
            "verification_message": result.verification_message,
            "evidence": [evidence_to_record(item) for item in result.evidence],
        }

    return server


mcp = create_mcp_server()


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DeepResearch-Agent 官方 MCP 服务端")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=PROJECT_ROOT,
        help="工作区根目录路径",
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="MCP 传输协议（默认 stdio，可选 streamable-http）",
    )
    parser.add_argument("--host", default="127.·1 0.0.1", help="HTTP 模式监听地址")
    parser.add_argument("--port", type=int, default=8000, help="HTTP 模式监听端口")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    server = create_mcp_server(workspace_root=args.workspace)
    if args.transport == "streamable-http":
        server.run(transport="streamable-http", host=args.host, port=args.port)
    else:
        server.run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
