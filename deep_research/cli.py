import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .config import PROJECT_ROOT, load_local_env, resolve_llm_connection
from .graph import ResearchRuntime, run_research_workflow, synthesize_report
from .ollama import OllamaChatClient
from .retrievers import DuckDuckGoSearch, Evidence, HybridRetriever, TavilySearch, WebSearch


class ChineseArgumentParser(argparse.ArgumentParser):
    def format_usage(self) -> str:
        return super().format_usage().replace("usage:", "用法：", 1)

    def format_help(self) -> str:
        return (
            super()
            .format_help()
            .replace("usage:", "用法：", 1)
            .replace("options:", "选项：", 1)
            .replace("show this help message and exit", "显示此帮助信息并退出")
        )

    def error(self, message: str) -> None:
        self.print_usage(sys.stderr)
        if "invalid choice" in message:
            detail = "参数取值不在允许范围内。"
        elif "required" in message:
            detail = "缺少必需参数。"
        else:
            detail = "请检查参数名称和格式。"
        self.exit(2, f"参数错误：{detail}\n")


def _parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    load_local_env()
    parser = ChineseArgumentParser(
        description="DeepResearch-Agent：联合检索公开网页、本地文档和 SQLite 数据源"
    )
    parser.add_argument(
        "--query",
        default="研究 qwen 模型的显存需求与性能比较",
        help="研究问题",
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=PROJECT_ROOT,
        help="包含本地语料和数据库的项目目录",
    )
    parser.add_argument(
        "--corpus-file",
        default="demo_research/knowledge_corpus.jsonl",
        help="本地 JSONL 文档路径（相对于项目目录）",
    )
    parser.add_argument(
        "--local-dir",
        default="research_sources",
        help="Markdown/PDF 文档目录（相对于项目目录）",
    )
    parser.add_argument(
        "--db-snapshot",
        default="demo_research/benchmark_metrics.sql",
        help="SQLite 数据库或 SQL 快照路径（相对于项目目录）",
    )
    parser.add_argument("--web-results", type=int, default=3, help="每个子问题最多检索的网页数")
    parser.add_argument(
        "--web-provider",
        choices=("tavily", "duckduckgo"),
        default=os.environ.get("WEB_SEARCH_PROVIDER") or "tavily",
        help="网页搜索服务（默认使用 tavily 官方 API，可选 duckduckgo）",
    )
    parser.add_argument(
        "--web-api-key-env",
        default="TAVILY_API_KEY",
        help="Tavily API 密钥所在的环境变量名",
    )
    parser.add_argument("--max-results", type=int, default=5, help="每个子问题最多检索的本地文档数")
    parser.add_argument(
        "--provider",
        choices=("local", "server", "api"),
        default=os.environ.get("LLM_PROVIDER", "local"),
        help="报告模型来源：本机 local、教师服务器 server 或外部 API（默认读取 .env）",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("LLM_MODEL", "qwen3.5:9b"),
        help="报告模型名称（默认读取 .env）",
    )
    parser.add_argument("--base-url", default="", help="覆盖模型接口地址")
    parser.add_argument(
        "--api-key-env",
        default="",
        help="覆盖模型 API 密钥环境变量名（api 模式默认读取 .env 中的 API_KEY_ENV 或 OPENAI_API_KEY）",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="仅模拟报告生成；仍会执行真实网页和本地数据检索",
    )
    parser.add_argument(
        "--context-budget",
        type=int,
        default=8192,
        help="研究反思和报告综合的最大输入 token 预算",
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=16384,
        help="Ollama 为单次请求分配的上下文窗口大小",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=2048,
        help="Ollama 单次响应的最大生成 token 数",
    )
    parser.add_argument(
        "--max-reflections",
        type=int,
        default=2,
        help="本机模型发现证据缺口后的最多补充检索轮数",
    )
    parser.add_argument(
        "--checkpoint-db",
        default=".deep_research/checkpoints.sqlite",
        help="LangGraph SQLite 检查点数据库路径（相对于项目目录，填 :memory: 则仅使用内存）",
    )
    parser.add_argument(
        "--thread-id",
        default="",
        help="研究会话线程 ID（留空则自动生成；指定已有 ID 并配合 --resume 可从检查点恢复）",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="从指定 --thread-id 的 SQLite 检查点恢复或读取已有研究结果",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=0,
        help="LangGraph 最大并发节点数（0 表示不限制并发；设为 1 可用于 API 控流或单线程顺畅跟读调试）",
    )
    parser.add_argument(
        "--require-all-sources",
        action="store_true",
        default=False,
        help="强制要求网页、本地文档与 SQLite 三类来源均至少命中 1 条（默认允许仅依赖网页等有结果的数据源）",
    )
    parser.add_argument(
        "--synthesis-provider",
        choices=("", "local", "server", "api"),
        default="",
        help="终稿综合阶段可选路由模型来源（留空则与 --provider 一致，如 9B 规划 + 27B/API 综合）",
    )
    parser.add_argument(
        "--synthesis-model",
        default="",
        help="终稿综合阶段可选路由模型名称（留空则与 --model 一致）",
    )
    parser.add_argument(
        "--synthesis-base-url",
        default="",
        help="终稿综合阶段模型接口地址覆盖",
    )
    parser.add_argument(
        "--synthesis-api-key-env",
        default="",
        help="终稿综合阶段 API 密钥环境变量名覆盖",
    )
    return parser.parse_args(argv)


def _create_web_search(args: argparse.Namespace) -> WebSearch:
    if args.web_provider == "duckduckgo":
        return DuckDuckGoSearch()
    api_key = os.environ.get(args.web_api_key_env, "")
    if not api_key:
        raise RuntimeError(
            f"未设置网页搜索密钥环境变量 {args.web_api_key_env}；"
            "请在 .env 或当前终端环境中配置，不要把密钥写入命令行。"
        )
    return TavilySearch(api_key)


def _synthesize(
    topic: str,
    evidence: List[Evidence],
    args: argparse.Namespace,
    connection: Optional[tuple[str, str]],
    ollama_client: Optional[OllamaChatClient] = None,
    unresolved_gaps: Optional[Sequence[str]] = None,
    conflicts: Optional[Sequence[str]] = None,
) -> tuple[str, List[Evidence], int]:
    return synthesize_report(
        topic=topic,
        evidence=evidence,
        context_budget=args.context_budget,
        provider=args.provider,
        model=getattr(args, "model", ""),
        connection=connection,
        ollama_client=ollama_client,
        mock=args.mock,
        unresolved_gaps=unresolved_gaps,
        conflicts=conflicts,
    )


def _print_graph_update(node_name: str, update: Dict[str, Any]) -> None:
    if node_name == "init":
        thread_id = update.get("thread_id", "")
        print(
            f"[会话线程] thread_id={thread_id}（若中途中断，可加 --thread-id {thread_id} --resume 续跑）",
            flush=True,
        )
    elif node_name == "resume":
        if update.get("completed"):
            print(
                f"[恢复检查点] 已从线程 {update.get('thread_id')} 读取完整持久化结果。",
                flush=True,
            )
        else:
            print(
                f"[恢复检查点] 从线程 {update.get('thread_id')} 断点继续执行：{update.get('pending_nodes')}",
                flush=True,
            )
    elif node_name == "plan":
        print(f"[研究主题] {update.get('topic', '')}", flush=True)
        print("[研究计划]", flush=True)
        for index, sub_query in enumerate(update.get("sub_queries") or [], start=1):
            print(f"  {index}. {sub_query}", flush=True)
    elif node_name == "research_worker":
        for batch in update.get("worker_outputs") or []:
            print(
                f"[并行子图] 第 {int(batch.get('round_index', 0)) + 1} 轮 "
                f"子问题#{int(batch.get('query_index', 0)) + 1} "
                f"({batch.get('thread_name', '')})：{batch.get('sub_query', '')} "
                f"-> 命中 {len(batch.get('evidence') or [])} 条",
                flush=True,
            )
    elif node_name == "merge_evidence":
        print(
            f"[确定性合并] 去重后共有 {len(update.get('evidence') or [])} 条可追溯来源。",
            flush=True,
        )
    elif node_name == "review_evidence":
        conflicts = update.get("conflicts") or []
        gaps = update.get("unresolved_gaps") or []
        pending = update.get("pending_queries") or []
        print(
            f"[冲突与缺口审查 {update.get('reflection_rounds', 0)}] "
            f"冲突数={len(conflicts)}，缺口数={len(gaps)}，"
            f"下一轮并行补证={len(pending)}",
            flush=True,
        )
        for query in pending:
            print(f"  - {query}", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(errors="backslashreplace")
    args = _parse_args(argv)
    if args.web_results < 1 or args.max_results < 1 or args.max_reflections < 0:
        print("参数错误：检索数量必须大于 0，反思轮数不能小于 0。", file=sys.stderr)
        return 2
    if args.context_budget < 256 or args.num_ctx <= args.context_budget + args.max_output_tokens:
        print(
            "参数错误：上下文预算至少为 256，且 --num-ctx 必须大于上下文预算与输出预算之和。",
            file=sys.stderr,
        )
        return 2
    if args.max_output_tokens < 1:
        print("参数错误：最大输出 token 数必须大于 0。", file=sys.stderr)
        return 2
    if args.resume and not args.thread_id.strip():
        print("参数错误：启用 --resume 时必须通过 --thread-id 指定要恢复的线程 ID。", file=sys.stderr)
        return 2
    if args.max_concurrency < 0:
        print("参数错误：最大并发节点数不能小于 0。", file=sys.stderr)
        return 2

    connection = None
    ollama_client = None
    synthesis_provider: Optional[str] = None
    synthesis_model = ""
    synthesis_connection = None
    synthesis_ollama_client = None
    if not args.mock:
        try:
            connection = resolve_llm_connection(
                args.provider,
                base_url=args.base_url,
                api_key_env=args.api_key_env,
            )
            if args.synthesis_provider or args.synthesis_model.strip():
                synthesis_provider = args.synthesis_provider or args.provider
                synthesis_model = args.synthesis_model.strip() or args.model
                synthesis_connection = resolve_llm_connection(
                    synthesis_provider,
                    base_url=args.synthesis_base_url,
                    api_key_env=args.synthesis_api_key_env,
                )
        except ValueError as error:
            print(f"模型配置错误：{error}", file=sys.stderr)
            return 2
        if args.provider == "local":
            ollama_client = OllamaChatClient(
                base_url=connection[0],
                model=args.model,
                num_ctx=args.num_ctx,
                num_predict=args.max_output_tokens,
            )
        if synthesis_provider == "local" and synthesis_connection is not None:
            synthesis_ollama_client = OllamaChatClient(
                base_url=synthesis_connection[0],
                model=synthesis_model,
                num_ctx=args.num_ctx,
                num_predict=args.max_output_tokens,
            )

    try:
        retriever = HybridRetriever(
            workspace_root=args.workspace,
            corpus_file=args.corpus_file,
            local_dir=args.local_dir,
            db_snapshot=args.db_snapshot,
            web_search=_create_web_search(args),
        )
        runtime = ResearchRuntime(
            retriever=retriever,
            provider=args.provider,
            model=args.model,
            connection=connection,
            ollama_client=ollama_client,
            mock=args.mock,
            max_results=args.max_results,
            web_results=args.web_results,
            context_budget=args.context_budget,
            max_reflections=args.max_reflections,
            require_all_sources=args.require_all_sources,
            synthesis_provider=synthesis_provider,
            synthesis_model=synthesis_model,
            synthesis_connection=synthesis_connection,
            synthesis_ollama_client=synthesis_ollama_client,
        )
        result = run_research_workflow(
            query=args.query,
            runtime=runtime,
            workspace_root=args.workspace,
            checkpoint_db=args.checkpoint_db,
            thread_id=args.thread_id,
            resume=args.resume,
            on_update=_print_graph_update,
            max_concurrency=args.max_concurrency or None,
        )
        if result.resumed_from_checkpoint:
            print(f"[研究主题] {result.topic}")
            print("[研究计划]")
            for index, sub_query in enumerate(result.sub_queries, start=1):
                print(f"  {index}. {sub_query}")

        print("\n[检索来源]")
        for item in result.evidence:
            location = f" — {item.url}" if item.url else ""
            print(f"  [{item.source_id}] {item.source_type}: {item.title}{location}")
        print("\n[研究报告]")
        print(result.report)
        print("\n[引用核验]")
        print(result.verification_message)
        metrics: Dict[str, Any] = {
            "source_counts": {
                source_type: sum(1 for item in result.evidence if item.source_type == source_type)
                for source_type in ("web", "local", "sql")
            },
            "citation_gate_passed": result.citation_gate_passed,
            "cited_source_ids": list(result.cited_source_ids),
            "unverified_source_ids": list(result.unverified_source_ids),
            "context_evidence_count": len(result.context_evidence_ids),
            "context_estimated_or_actual_tokens": result.synthesis_tokens,
            "context_token_budget": args.context_budget,
            "reflection_rounds": result.reflection_rounds,
            "thread_id": result.thread_id,
            "checkpoint_db": result.checkpoint_db,
            "checkpoint_count": result.checkpoint_count,
            "parallel_worker_runs": result.parallel_worker_runs,
            "conflicts_detected": len(result.conflicts),
            "resumed_from_checkpoint": result.resumed_from_checkpoint,
        }
        if ollama_client is not None:
            metrics["ollama_usage"] = ollama_client.usage_summary()
        print("\n[运行指标]")
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        return 0 if result.citation_gate_passed else 1
    except (OSError, PermissionError, ValueError, RuntimeError) as error:
        print(f"研究失败：{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
