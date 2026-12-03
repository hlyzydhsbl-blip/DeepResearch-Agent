import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, List
from unittest.mock import patch

from deep_research.checkpoints import list_checkpoint_threads, load_checkpoint_detail
from deep_research.config import resolve_llm_connection
from deep_research.graph import ResearchRuntime, run_research_workflow
from deep_research.planner import EvidenceReview, ResearchPlan
from deep_research.retrievers import Evidence, HybridRetriever
from mcp_server import create_mcp_server
from streamlit_app import (
    _render_report_tab,
    _render_sources_tab,
    build_dynamic_retriever,
    detail_to_view_state,
    extract_ordered_citations,
    filter_evidence_items,
    format_stream_event_line,
    highlight_citations_markdown,
    sanitize_upload_filename,
    save_uploaded_sources,
    workflow_result_to_view_state,
)


def _drive_sync_coro(coro: Any) -> Any:
    try:
        coro.send(None)
    except StopIteration as stop:
        return stop.value
    finally:
        coro.close()
    raise AssertionError("预期同步协程直接返回结果，但出现了挂起点。")


def _invoke_mcp_tool(server: Any, name: str, arguments: dict) -> Any:
    tool = server._tool_manager.get_tool(name)
    if tool is None:
        raise AssertionError(f"未找到 MCP 工具：{name}")
    validated = tool.fn_metadata.validate_arguments(arguments)
    raw = tool.fn(**validated)
    return tool.fn_metadata.convert_result(raw)


def _create_sample_workspace(root: Path) -> None:
    (root / "demo_research").mkdir(parents=True, exist_ok=True)
    (root / "research_sources").mkdir(parents=True, exist_ok=True)
    corpus_rows = [
        {"source_id": "DOC-101", "title": "qwen 显存记录", "content": "qwen3.5:9b 量化显存约 6.6GB。"},
        {"source_id": "DOC-102", "title": "路由架构", "content": "9B 与 27B 路由降低端到端延迟。"},
    ]
    (root / "demo_research" / "knowledge_corpus.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in corpus_rows) + "\n",
        encoding="utf-8",
    )
    (root / "research_sources" / "notes.md").write_text(
        "# 本地测试笔记\nqwen 模型在 12GB 显卡上建议控制在 16384 上下文内。",
        encoding="utf-8",
    )
    (root / "demo_research" / "benchmark_metrics.sql").write_text(
        "CREATE TABLE model_benchmarks (model_name TEXT, vram_gb REAL, pass_at_1 REAL);"
        "INSERT INTO model_benchmarks VALUES ('qwen3.5:9b', 6.6, 76.5);"
        "INSERT INTO model_benchmarks VALUES ('qwen3.8:27b', 18.4, 88.0);",
        encoding="utf-8",
    )


class CheckpointStoreTests(unittest.TestCase):
    def test_lists_threads_and_builds_multi_round_reflection_tree(self) -> None:
        class QueryMappedWebSearch:
            def search(self, query: str, max_results: int = 5) -> List[Evidence]:
                tag = "EXTRA" if "补充" in query else "BASE"
                return [
                    Evidence(
                        source_id=f"WEB-{tag}01",
                        source_type="web",
                        title=f"{query} 网页",
                        content=f"{query} 检索摘要。",
                        url=f"https://example.com/{tag.lower()}",
                    )
                ]

        def reviewer(topic, plan, evidence, round_index) -> EvidenceReview:
            if round_index == 0:
                return EvidenceReview(
                    conflicts=("本地与网页口径不同",),
                    remaining_gaps=("缺少补充实测",),
                    follow_up_queries=("补充实测 qwen",),
                )
            return EvidenceReview(conflicts=(), remaining_gaps=(), follow_up_queries=())

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            _create_sample_workspace(root)
            runtime = ResearchRuntime(
                retriever=HybridRetriever(workspace_root=root, web_search=QueryMappedWebSearch()),
                provider="local",
                mock=True,
                max_reflections=2,
                custom_planner=lambda topic: ResearchPlan(
                    topic=topic,
                    sub_queries=("qwen 显存", "qwen 路由"),
                ),
                custom_reviewer=reviewer,
            )
            result = run_research_workflow(
                "检查点反射树测试",
                runtime,
                workspace_root=root,
                checkpoint_db="checkpoints/ui.sqlite",
                thread_id="ui-tree-01",
            )
            self.assertTrue(result.citation_gate_passed)

            threads = list_checkpoint_threads(root, checkpoint_db="checkpoints/ui.sqlite")
            self.assertEqual(len(threads), 1)
            self.assertEqual(threads[0].thread_id, "ui-tree-01")
            self.assertTrue(threads[0].completed)
            self.assertEqual(threads[0].reflection_rounds, 2)
            self.assertEqual(threads[0].parallel_worker_runs, 3)

            detail = load_checkpoint_detail(
                root,
                thread_id="ui-tree-01",
                checkpoint_db="checkpoints/ui.sqlite",
            )
            self.assertEqual(len(detail.reflection_tree), 2)
            self.assertEqual(len(detail.reflection_tree[0].workers), 2)
            self.assertEqual(detail.reflection_tree[0].conflicts, ("本地与网页口径不同",))
            self.assertEqual(detail.reflection_tree[0].follow_up_queries, ("补充实测 qwen",))
            self.assertEqual(len(detail.reflection_tree[1].workers), 1)
            self.assertEqual(detail.reflection_tree[1].conflicts, ())

            with self.assertRaises(PermissionError):
                list_checkpoint_threads(root, checkpoint_db="../outside.sqlite")

    def test_checkpoint_list_and_detail_report_exact_langgraph_next_node(self) -> None:
        class StaticWebSearch:
            def search(self, query: str, max_results: int = 5) -> List[Evidence]:
                return [
                    Evidence(
                        source_id="WEB-NEXT01",
                        source_type="web",
                        title="测试网页",
                        content="qwen 显存测试内容。",
                        url="https://example.com/next",
                    )
                ]

        def failing_reviewer(topic, plan, evidence, round_index) -> EvidenceReview:
            raise RuntimeError("模拟 review_evidence 中断")

        def ok_reviewer(topic, plan, evidence, round_index) -> EvidenceReview:
            return EvidenceReview(conflicts=(), remaining_gaps=(), follow_up_queries=())

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            _create_sample_workspace(root)
            checkpoint_db = "checkpoints/exact_next.sqlite"
            retriever = HybridRetriever(workspace_root=root, web_search=StaticWebSearch())
            planner = lambda topic: ResearchPlan(topic=topic, sub_queries=("qwen 显存",))

            review_fail_runtime = ResearchRuntime(
                retriever=retriever,
                provider="local",
                mock=True,
                max_reflections=1,
                custom_planner=planner,
                custom_reviewer=failing_reviewer,
            )
            with self.assertRaisesRegex(RuntimeError, "模拟 review_evidence 中断"):
                run_research_workflow(
                    "在审查节点中断",
                    review_fail_runtime,
                    workspace_root=root,
                    checkpoint_db=checkpoint_db,
                    thread_id="thread-stop-review",
                )

            synthesize_fail_runtime = ResearchRuntime(
                retriever=retriever,
                provider="local",
                mock=False,
                ollama_client=None,
                max_reflections=1,
                custom_planner=planner,
                custom_reviewer=ok_reviewer,
            )
            with self.assertRaisesRegex(RuntimeError, "本机 Ollama 客户端未初始化"):
                run_research_workflow(
                    "在合成节点中断",
                    synthesize_fail_runtime,
                    workspace_root=root,
                    checkpoint_db=checkpoint_db,
                    thread_id="thread-stop-synth",
                )

            done_runtime = ResearchRuntime(
                retriever=retriever,
                provider="local",
                mock=True,
                max_reflections=0,
                custom_planner=planner,
                custom_reviewer=ok_reviewer,
            )
            run_research_workflow(
                "已完成会话",
                done_runtime,
                workspace_root=root,
                checkpoint_db=checkpoint_db,
                thread_id="thread-completed",
            )

            summaries = {
                item.thread_id: item
                for item in list_checkpoint_threads(root, checkpoint_db=checkpoint_db)
            }
            self.assertEqual(summaries["thread-stop-review"].pending_nodes, ("review_evidence",))
            self.assertFalse(summaries["thread-stop-review"].completed)
            self.assertEqual(summaries["thread-stop-synth"].pending_nodes, ("synthesize",))
            self.assertFalse(summaries["thread-stop-synth"].completed)
            self.assertEqual(summaries["thread-completed"].pending_nodes, ())
            self.assertTrue(summaries["thread-completed"].completed)

            review_detail = load_checkpoint_detail(root, "thread-stop-review", checkpoint_db)
            synth_detail = load_checkpoint_detail(root, "thread-stop-synth", checkpoint_db)
            done_detail = load_checkpoint_detail(root, "thread-completed", checkpoint_db)
            self.assertEqual(review_detail.pending_nodes, ("review_evidence",))
            self.assertFalse(review_detail.completed)
            self.assertEqual(synth_detail.pending_nodes, ("synthesize",))
            self.assertFalse(synth_detail.completed)
            self.assertEqual(done_detail.pending_nodes, ())
            self.assertTrue(done_detail.completed)


class McpServerTests(unittest.TestCase):
    def test_mcp_server_registers_and_executes_all_five_tools(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            _create_sample_workspace(root)
            server = create_mcp_server(workspace_root=root)

            tools = _drive_sync_coro(server.list_tools())
            tool_names = {tool.name for tool in tools}
            self.assertEqual(
                tool_names,
                {
                    "search_local_knowledge",
                    "search_web_sources",
                    "query_benchmark_sql",
                    "get_research_checkpoint",
                    "run_deep_research",
                },
            )

            local_res = _invoke_mcp_tool(
                server,
                "search_local_knowledge",
                {"query": "qwen 显存", "max_results": 3},
            )
            local_payload = json.loads(local_res.content[0].text)
            self.assertGreaterEqual(local_payload["count"], 1)
            self.assertTrue(local_payload["results"][0]["source_id"].startswith("DOC-"))

            sql_res = _invoke_mcp_tool(
                server,
                "query_benchmark_sql",
                {"table_name": "model_benchmarks"},
            )
            sql_payload = json.loads(sql_res.content[0].text)
            self.assertEqual(sql_payload["table_count"], 1)
            self.assertEqual(sql_payload["tables"][0]["source_id"], "SQL-BENCH")
            self.assertEqual(len(sql_payload["tables"][0]["rows"]), 2)

            web_item = Evidence(
                "WEB-MCP01",
                "web",
                "Tavily MCP 测试结果",
                "通过官方 API 检索到的 qwen 显存数据。",
                "https://example.com/mcp",
            )
            with patch.dict("os.environ", {"TAVILY_API_KEY": "test-tavily-key"}, clear=False), patch(
                "deep_research.retrievers.TavilySearch.search",
                return_value=[web_item],
            ):
                web_res = _invoke_mcp_tool(
                    server,
                    "search_web_sources",
                    {"query": "qwen 显存", "max_results": 2},
                )
                web_payload = json.loads(web_res.content[0].text)
                self.assertEqual(web_payload["provider"], "tavily")
                self.assertEqual(web_payload["results"][0]["source_id"], "WEB-MCP01")

                run_res = _invoke_mcp_tool(
                    server,
                    "run_deep_research",
                    {
                        "query": "qwen 显存",
                        "mock": True,
                        "thread_id": "mcp-thread-01",
                        "checkpoint_db": "checkpoints/mcp.sqlite",
                    },
                )
                run_payload = json.loads(run_res.content[0].text)
                self.assertEqual(run_payload["thread_id"], "mcp-thread-01")
                self.assertTrue(run_payload["citation_gate_passed"])
                self.assertGreaterEqual(run_payload["source_counts"]["web"], 1)
                self.assertGreaterEqual(run_payload["source_counts"]["local"], 1)
                self.assertGreaterEqual(run_payload["source_counts"]["sql"], 1)

            ckpt_list_res = _invoke_mcp_tool(
                server,
                "get_research_checkpoint",
                {"checkpoint_db": "checkpoints/mcp.sqlite"},
            )
            ckpt_list_payload = json.loads(ckpt_list_res.content[0].text)
            self.assertEqual(ckpt_list_payload["mode"], "list")
            self.assertEqual(ckpt_list_payload["threads"][0]["thread_id"], "mcp-thread-01")

            ckpt_detail_res = _invoke_mcp_tool(
                server,
                "get_research_checkpoint",
                {"thread_id": "mcp-thread-01", "checkpoint_db": "checkpoints/mcp.sqlite"},
            )
            ckpt_detail_payload = json.loads(ckpt_detail_res.content[0].text)
            self.assertEqual(ckpt_detail_payload["mode"], "detail")
            self.assertTrue(ckpt_detail_payload["completed"])
            self.assertIn("DOC-101", ckpt_detail_payload["cited_source_ids"])

            with self.assertRaises(PermissionError):
                _invoke_mcp_tool(
                    server,
                    "query_benchmark_sql",
                    {"db_snapshot": "../outside.sql"},
                )


class ConfigResolutionTests(unittest.TestCase):
    def test_api_provider_reads_api_key_env_and_local_stays_independent(self) -> None:
        with patch.dict(
            "os.environ",
            {
                "API_KEY_ENV": "DEEPSEEK_API_KEY",
                "DEEPSEEK_API_KEY": "sk-test-deepseek",
                "API_BASE_URL": "https://api.deepseek.com/v1",
                "OPENAI_API_KEY": "",
            },
            clear=False,
        ):
            api_url, api_key = resolve_llm_connection("api")
            self.assertEqual(api_url, "https://api.deepseek.com/v1")
            self.assertEqual(api_key, "sk-test-deepseek")

        with patch.dict(
            "os.environ",
            {
                "API_KEY_ENV": "DEEPSEEK_API_KEY",
                "DEEPSEEK_API_KEY": "",
            },
            clear=False,
        ):
            local_url, local_key = resolve_llm_connection("local")
            self.assertEqual(local_url, "http://localhost:11434/v1")
            self.assertEqual(local_key, "ollama")


class StreamlitWorkbenchTests(unittest.TestCase):
    def test_citation_extraction_highlighting_filtering_and_view_state(self) -> None:
        report = "结论一 [DOC-101]，结论二 [WEB-ABC123]，再引 [DOC-101] 与幻觉 [SQL-999]。"
        ordered = extract_ordered_citations(report)
        self.assertEqual(ordered, ["DOC-101", "WEB-ABC123", "SQL-999"])

        highlighted = highlight_citations_markdown(report, ["DOC-101", "WEB-ABC123"])
        self.assertIn("**`[DOC-101]`**", highlighted)
        self.assertIn("~~`[SQL-999]`~~ *(未核验)*", highlighted)

        items = [
            Evidence("DOC-101", "local", "显存笔记", "6.6GB 显存"),
            Evidence("WEB-ABC123", "web", "网页评测", "吞吐量对比", "https://example.com"),
            Evidence("SQL-BENCH", "sql", "SQLite 表", "基准数据"),
        ]
        self.assertEqual(
            [item.source_id for item in filter_evidence_items(items, source_type="web")],
            ["WEB-ABC123"],
        )
        self.assertEqual(
            [item.source_id for item in filter_evidence_items(items, keyword="吞吐")],
            ["WEB-ABC123"],
        )
        self.assertEqual(
            [
                item.source_id
                for item in filter_evidence_items(items, cited_only=True, cited_ids=["DOC-101"])
            ],
            ["DOC-101"],
        )

        self.assertIn(
            "demo-1",
            format_stream_event_line("init", {"thread_id": "demo-1"}),
        )
        self.assertIn(
            "3",
            format_stream_event_line("plan", {"sub_queries": ["a", "b", "c"]}),
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            _create_sample_workspace(root)
            web_item = Evidence("WEB-UI01", "web", "网页", "内容", "https://example.com")
            with patch.dict("os.environ", {"TAVILY_API_KEY": "k"}, clear=False), patch(
                "deep_research.retrievers.TavilySearch.search",
                return_value=[web_item],
            ):
                runtime = ResearchRuntime(
                    retriever=HybridRetriever(workspace_root=root),
                    provider="local",
                    mock=True,
                    max_reflections=0,
                )
                result = run_research_workflow(
                    "qwen 显存",
                    runtime,
                    workspace_root=root,
                    checkpoint_db="checkpoints/view.sqlite",
                    thread_id="ui-view-01",
                )
            view_from_result = workflow_result_to_view_state(result, root)
            detail = load_checkpoint_detail(root, "ui-view-01", "checkpoints/view.sqlite")
            view_from_detail = detail_to_view_state(detail)
            self.assertEqual(view_from_result["thread_id"], view_from_detail["thread_id"])
            self.assertEqual(
                len(view_from_result["reflection_tree"]),
                len(view_from_detail["reflection_tree"]),
            )

    def test_report_and_sources_tabs_generate_unique_widget_keys_when_source_selected(
        self,
    ) -> None:
        class _DummyContext:
            def __enter__(self) -> "_DummyContext":
                return self

            def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
                return False

        class _FakeStreamlit:
            def __init__(self) -> None:
                self.session_state: dict = {"selected_source_id": "WEB-69FCF7FF6E"}
                self.widget_keys: List[str] = []
                self.text_area_keys: List[str] = []

            def _record_key(self, key: Any, *, is_text_area: bool = False) -> None:
                if key is not None:
                    key_str = str(key)
                    self.widget_keys.append(key_str)
                    if is_text_area:
                        self.text_area_keys.append(key_str)

            def columns(self, spec: Any) -> List["_FakeStreamlit"]:
                count = spec if isinstance(spec, int) else len(spec)
                return [self for _ in range(count)]

            def container(self, **kwargs: Any) -> _DummyContext:
                return _DummyContext()

            def expander(self, *args: Any, **kwargs: Any) -> _DummyContext:
                return _DummyContext()

            def button(self, *args: Any, key: Any = None, **kwargs: Any) -> bool:
                self._record_key(key)
                return False

            def text_area(
                self, *args: Any, value: str = "", key: Any = None, **kwargs: Any
            ) -> str:
                self._record_key(key, is_text_area=True)
                return value

            def selectbox(
                self, *args: Any, options: Any = ("全部",), key: Any = None, **kwargs: Any
            ) -> Any:
                self._record_key(key)
                return options[0]

            def text_input(
                self, *args: Any, value: str = "", key: Any = None, **kwargs: Any
            ) -> str:
                self._record_key(key)
                return value

            def checkbox(
                self, *args: Any, value: bool = False, key: Any = None, **kwargs: Any
            ) -> bool:
                self._record_key(key)
                return value

            def success(self, *args: Any, **kwargs: Any) -> None:
                pass

            def error(self, *args: Any, **kwargs: Any) -> None:
                pass

            def warning(self, *args: Any, **kwargs: Any) -> None:
                pass

            def info(self, *args: Any, **kwargs: Any) -> None:
                pass

            def markdown(self, *args: Any, **kwargs: Any) -> None:
                pass

            def subheader(self, *args: Any, **kwargs: Any) -> None:
                pass

            def caption(self, *args: Any, **kwargs: Any) -> None:
                pass

        fake_st = _FakeStreamlit()
        view = {
            "thread_id": "research-ui-dup-test",
            "report": "烟台天气晴 [WEB-69FCF7FF6E]，本地补充 [DOC-101]。",
            "verification_message": "引用核验通过",
            "citation_gate_passed": True,
            "completed": True,
            "cited_source_ids": ["WEB-69FCF7FF6E", "DOC-101"],
            "evidence": [
                Evidence(
                    source_id="WEB-69FCF7FF6E",
                    source_type="web",
                    title="烟台 - 实时气象数据",
                    content="湿度 65%，空气质量 45。",
                    url="https://example.com/weather",
                ),
                Evidence(
                    source_id="DOC-101",
                    source_type="local",
                    title="本地笔记",
                    content="补充内容。",
                ),
            ],
        }

        _render_report_tab(fake_st, view)
        _render_sources_tab(fake_st, view)

        self.assertEqual(len(fake_st.text_area_keys), 3)
        self.assertEqual(len(fake_st.widget_keys), len(set(fake_st.widget_keys)))

    def test_uploaded_markdown_and_csv_work_with_default_demo_disabled(self) -> None:
        class EmptyWebSearch:
            def search(self, query: str, max_results: int = 5) -> List[Evidence]:
                return []

        class SingleWebSearch:
            def search(self, query: str, max_results: int = 5) -> List[Evidence]:
                return [
                    Evidence(
                        source_id="WEB-CUSTOM01",
                        source_type="web",
                        title="网页补充",
                        content="纯网页内容。",
                        url="https://example.com/custom",
                    )
                ]

        self.assertEqual(sanitize_upload_filename("..\\dir\\report.md"), "report.md")
        with self.assertRaises(ValueError):
            sanitize_upload_filename("payload.exe")

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            _create_sample_workspace(root)

            first_upload = save_uploaded_sources(
                root,
                "sess-1",
                [("stale_note.txt", "旧笔记内容".encode("utf-8"))],
            )
            self.assertEqual(len(first_upload["doc_files"]), 1)
            stale_path = root / first_upload["doc_files"][0]
            self.assertTrue(stale_path.is_file())

            second_payload = [
                ("custom_note.md", "# 自建知识库\n私有显存测试结论：推荐 24GB 显卡。\n".encode("utf-8")),
                ("custom_note.md", "# 自建知识库补充\n补充条目。\n".encode("utf-8")),
                ("metrics.csv", "模型名称,显存占用\nQwen3-32B,20.5\n".encode("utf-8-sig")),
            ]
            second_upload = save_uploaded_sources(
                root,
                "sess-1",
                second_payload,
            )
            self.assertFalse(stale_path.exists())
            self.assertEqual(len(second_upload["doc_files"]), 2)
            self.assertEqual(len(second_upload["csv_files"]), 1)

            idempotent_upload = save_uploaded_sources(
                root,
                "sess-1",
                second_payload,
            )
            self.assertEqual(idempotent_upload, second_upload)

            locked_path = root / second_upload["doc_files"][0]
            with locked_path.open("rb"):
                locked_fallback = save_uploaded_sources(
                    root,
                    "sess-1",
                    [("fresh_note.txt", "# 全新批次\n旧目录被占用时新批次仍可独立读取。\n".encode("utf-8"))],
                )
            self.assertNotEqual(locked_fallback["doc_dir"], second_upload["doc_dir"])
            self.assertEqual(len(locked_fallback["doc_files"]), 1)
            locked_retriever = build_dynamic_retriever(
                root,
                web_search=EmptyWebSearch(),
                use_default_demo_sources=False,
                uploaded_doc_dir=locked_fallback["doc_dir"],
            )
            locked_docs = locked_retriever.search_local("全新批次")
            self.assertEqual(len(locked_docs), 1)
            self.assertEqual(locked_docs[0].title, "全新批次")

            second_upload = save_uploaded_sources(
                root,
                "sess-1",
                second_payload,
            )

            custom_retriever = build_dynamic_retriever(
                root,
                web_search=EmptyWebSearch(),
                use_default_demo_sources=False,
                uploaded_doc_dir=second_upload["doc_dir"],
                uploaded_csv_files=second_upload["csv_files"],
            )
            runtime = ResearchRuntime(
                retriever=custom_retriever,
                provider="local",
                mock=True,
                max_reflections=0,
                custom_planner=lambda topic: ResearchPlan(
                    topic=topic,
                    sub_queries=("自建知识库 显存",),
                ),
            )
            result = run_research_workflow(
                "自定义资料与CSV研究",
                runtime,
                workspace_root=root,
                checkpoint_db=":memory:",
            )
            self.assertTrue(result.citation_gate_passed)
            source_ids = {item.source_id for item in result.evidence}
            self.assertNotIn("DOC-101", source_ids)
            self.assertNotIn("SQL-BENCH", source_ids)
            self.assertEqual({item.source_type for item in result.evidence}, {"local", "sql"})
            sql_items = [item for item in result.evidence if item.source_type == "sql"]
            self.assertEqual(len(sql_items), 1)
            self.assertIn("Qwen3-32B", sql_items[0].content)
            self.assertIn("显存占用", sql_items[0].content)

            web_only_retriever = build_dynamic_retriever(
                root,
                web_search=SingleWebSearch(),
                use_default_demo_sources=False,
            )
            web_only_result = run_research_workflow(
                "关闭示例且无上传文件仅网页",
                ResearchRuntime(
                    retriever=web_only_retriever,
                    provider="local",
                    mock=True,
                    max_reflections=0,
                    custom_planner=lambda topic: ResearchPlan(
                        topic=topic,
                        sub_queries=("纯网页研究",),
                    ),
                ),
                workspace_root=root,
                checkpoint_db=":memory:",
            )
            self.assertTrue(web_only_result.citation_gate_passed)
            self.assertEqual(
                {item.source_id for item in web_only_result.evidence},
                {"WEB-CUSTOM01"},
            )


if __name__ == "__main__":
    unittest.main()
