import contextlib
import io
import json
import sqlite3
import ssl
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError

from deep_research.cli import _parse_args, _synthesize, main
from deep_research.graph import ResearchRuntime, run_research_workflow
from deep_research.ollama import OllamaReply, strip_think_tags
from deep_research.planner import (
    TRUNCATION_NOTICE,
    EvidenceReview,
    ResearchPlan,
    estimate_message_tokens,
    prepare_evidence_context,
    reflect_on_evidence_with_ollama,
)
from deep_research.retrievers import (
    DuckDuckGoHTMLParser,
    Evidence,
    HybridRetriever,
    SQLiteRetriever,
    TavilySearch,
    _normalize_search_url,
)
from deep_research.verifier import verify_citations


class RetrieverTests(unittest.TestCase):
    def test_duckduckgo_html_results_and_redirects(self) -> None:
        parser = DuckDuckGoHTMLParser()
        parser.feed(
            '<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Farticle">'
            "Example result</a>"
            '<div class="result__snippet">A <b>useful</b> snippet.</div>'
        )
        self.assertEqual(len(parser.results), 1)
        self.assertEqual(parser.results[0]["title"], "Example result")
        self.assertEqual(parser.results[0]["snippet"], "A useful snippet.")
        self.assertEqual(
            _normalize_search_url(parser.results[0]["url"]),
            "https://example.com/article",
        )

    def test_tavily_results_are_converted_to_citable_web_evidence(self) -> None:
        response = MagicMock()
        response.read.return_value = json.dumps(
            {
                "results": [
                    {
                        "title": "Qwen GPU requirements",
                        "url": "https://example.com/qwen",
                        "content": "The model requires available GPU memory.",
                    }
                ]
            }
        ).encode("utf-8")
        request_context = MagicMock()
        request_context.__enter__.return_value = response
        with patch(
            "deep_research.retrievers.urlopen",
            return_value=request_context,
        ) as urlopen_mock:
            results = TavilySearch("test-key").search("qwen VRAM", max_results=1)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].source_type, "web")
        self.assertEqual(results[0].title, "Qwen GPU requirements")
        self.assertTrue(results[0].source_id.startswith("WEB-"))
        request_payload = json.loads(urlopen_mock.call_args.args[0].data.decode("utf-8"))
        self.assertEqual(request_payload["query"], "qwen VRAM")
        self.assertEqual(request_payload["max_results"], 1)

    def test_tavily_retries_transient_ssl_eof_and_fails_fast_on_auth_error(self) -> None:
        response = MagicMock()
        response.read.return_value = json.dumps(
            {
                "results": [
                    {
                        "title": "Recovered result",
                        "url": "https://example.com/recovered",
                        "content": "Recovered after transient SSL EOF.",
                    }
                ]
            }
        ).encode("utf-8")
        request_context = MagicMock()
        request_context.__enter__.return_value = response

        eof_error = ssl.SSLEOFError(8, "EOF occurred in violation of protocol")
        with patch(
            "deep_research.retrievers.urlopen",
            side_effect=[URLError(eof_error), eof_error, request_context],
        ) as urlopen_mock:
            results = TavilySearch(
                "test-key",
                max_retries=2,
                retry_backoff=0.0,
            ).search("qwen VRAM", max_results=1)

        self.assertEqual(urlopen_mock.call_count, 3)
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0].source_id.startswith("WEB-"))
        sent_headers = {
            k.lower(): v for k, v in urlopen_mock.call_args.args[0].header_items()
        }
        self.assertEqual(sent_headers.get("connection"), "close")

        with patch(
            "deep_research.retrievers.urlopen",
            side_effect=HTTPError(
                TavilySearch.endpoint,
                401,
                "Unauthorized",
                {},
                None,
            ),
        ) as auth_mock:
            with self.assertRaisesRegex(RuntimeError, r"HTTP 401.*TAVILY_API_KEY"):
                TavilySearch("bad-key", max_retries=2, retry_backoff=0.0).search(
                    "qwen VRAM",
                    max_results=1,
                )
        self.assertEqual(auth_mock.call_count, 1)

        with patch(
            "deep_research.retrievers.urlopen",
            side_effect=ssl.SSLEOFError(8, "EOF occurred in violation of protocol"),
        ) as exhausted_mock:
            with self.assertRaisesRegex(RuntimeError, r"已重试 2 次"):
                TavilySearch("test-key", max_retries=2, retry_backoff=0.0).search(
                    "qwen VRAM",
                    max_results=1,
                )
        self.assertEqual(exhausted_mock.call_count, 3)

    def test_local_markdown_and_sqlite_sources_are_retrieved(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "demo_research").mkdir()
            (root / "research_sources").mkdir()
            corpus = {
                "source_id": "DOC-101",
                "title": "模型显存测试",
                "content": "qwen 模型使用 12GB 显存。",
            }
            (root / "demo_research" / "corpus.jsonl").write_text(
                json.dumps(corpus, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            (root / "research_sources" / "notes.md").write_text(
                "# 本地模型记录\nqwen 模型吞吐性能良好。",
                encoding="utf-8",
            )
            sql_path = root / "demo_research" / "metrics.sql"
            sql_path.write_text(
                "CREATE TABLE model_benchmarks (model_name TEXT, pass_at_1 REAL);"
                "INSERT INTO model_benchmarks VALUES ('qwen-test', 91.0);",
                encoding="utf-8",
            )

            retriever = HybridRetriever(
                workspace_root=root,
                corpus_file="demo_research/corpus.jsonl",
                local_dir="research_sources",
                db_snapshot="demo_research/metrics.sql",
            )
            local = retriever.search_local("qwen 模型")
            database = SQLiteRetriever(root, "demo_research/metrics.sql").search()

            local_ids = {item.source_id for item in local}
            self.assertIn("DOC-101", local_ids)
            self.assertEqual(len(local_ids), 2)
            self.assertTrue(any(item.title == "本地模型记录" for item in local))
            self.assertEqual(database[0].source_id, "SQL-BENCH")
            self.assertIn("qwen-test", database[0].content)

    def test_sqlite_database_file_is_opened_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            database_path = root / "metrics.db"
            connection = sqlite3.connect(database_path)
            connection.execute("CREATE TABLE model_benchmarks (model_name TEXT)")
            connection.execute("INSERT INTO model_benchmarks VALUES ('qwen-test')")
            connection.commit()
            connection.close()

            evidence = SQLiteRetriever(root, "metrics.db").search()
            self.assertEqual(evidence[0].source_id, "SQL-BENCH")
            with self.assertRaises(sqlite3.OperationalError):
                read_only = sqlite3.connect(database_path.as_uri() + "?mode=ro", uri=True)
                try:
                    read_only.execute("INSERT INTO model_benchmarks VALUES ('blocked')")
                finally:
                    read_only.close()

    def test_pdf_text_is_available_to_local_search(self) -> None:
        from pypdf import PdfWriter
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "demo_research").mkdir()
            local_dir = root / "research_sources"
            local_dir.mkdir()
            (root / "demo_research" / "corpus.jsonl").write_text(
                json.dumps(
                    {"source_id": "DOC-101", "title": "Unrelated", "content": "other topic"},
                )
                + "\n",
                encoding="utf-8",
            )

            writer = PdfWriter()
            page = writer.add_blank_page(width=200, height=100)
            font = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                }
            )
            page[NameObject("/Resources")] = DictionaryObject(
                {
                    NameObject("/Font"): DictionaryObject(
                        {NameObject("/F1"): font}
                    )
                }
            )
            content = DecodedStreamObject()
            content.set_data(b"BT /F1 12 Tf 10 50 Td (qwen local pdf) Tj ET")
            page[NameObject("/Contents")] = content
            with (local_dir / "report.pdf").open("wb") as pdf_file:
                writer.write(pdf_file)

            retriever = HybridRetriever(
                workspace_root=root,
                corpus_file="demo_research/corpus.jsonl",
                local_dir="research_sources",
                db_snapshot="demo_research/metrics.sql",
            )
            results = retriever.search_local("qwen pdf")
            self.assertEqual(len(results), 1)
            self.assertTrue(results[0].source_id.startswith("DOC-"))
            self.assertIn("qwen local pdf", results[0].content)

    def test_hybrid_retriever_defaults_to_tavily_api_search(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "demo_research").mkdir()
            (root / "demo_research" / "corpus.jsonl").write_text(
                json.dumps(
                    {
                        "source_id": "DOC-101",
                        "title": "qwen 模型性能",
                        "content": "qwen 模型的本地测试说明。",
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            (root / "demo_research" / "metrics.sql").write_text(
                "CREATE TABLE model_benchmarks (model_name TEXT, score REAL);"
                "INSERT INTO model_benchmarks VALUES ('qwen-test', 91.0);",
                encoding="utf-8",
            )
            retriever = HybridRetriever(
                workspace_root=root,
                corpus_file="demo_research/corpus.jsonl",
                db_snapshot="demo_research/metrics.sql",
            )

            with patch.dict("os.environ", {"TAVILY_API_KEY": ""}, clear=False):
                with self.assertRaisesRegex(RuntimeError, "TAVILY_API_KEY"):
                    retriever.search("qwen 模型", web_results=1)

            tavily_item = Evidence(
                "WEB-TAVILY01",
                "web",
                "Tavily 官方结果",
                "通过 Tavily API 返回的公开资料。",
                "https://example.com/tavily",
            )
            with patch.dict("os.environ", {"TAVILY_API_KEY": "test-tavily-key"}, clear=False), patch(
                "deep_research.retrievers.TavilySearch.search",
                return_value=[tavily_item],
            ) as tavily_mock:
                results = retriever.search("qwen 模型", web_results=1, include_sql=False)

            tavily_mock.assert_called_once_with("qwen 模型", max_results=1)
            self.assertIn("WEB-TAVILY01", [item.source_id for item in results])


class CitationGateTests(unittest.TestCase):
    def test_accepts_retrieved_sources_and_rejects_unretrieved_sources(self) -> None:
        accepted = verify_citations(
            "事实来自 [DOC-101] 和 [WEB-ABCDEF1234]。",
            {"DOC-101", "WEB-ABCDEF1234"},
        )
        rejected = verify_citations("事实来自 [DOC-999]。", {"DOC-101"})
        self.assertTrue(accepted.passed)
        self.assertFalse(rejected.passed)
        self.assertEqual(rejected.unverified_ids, {"DOC-999"})


class LocalModelPreparationTests(unittest.TestCase):
    def test_think_content_is_removed_without_dropping_the_answer(self) -> None:
        self.assertEqual(
            strip_think_tags("<think>private reasoning</think>答案 <think>more</think>"),
            "答案",
        )

    def test_evidence_is_truncated_to_the_context_budget(self) -> None:
        evidence = [
            Evidence("DOC-101", "local", "长文档", "证据内容。" * 2000),
        ]
        context = prepare_evidence_context(
            "研究助手",
            "研究主题：模型性能",
            evidence,
            token_budget=600,
        )

        self.assertLessEqual(context.estimated_tokens, 600)
        self.assertEqual(context.truncated_source_ids, ("DOC-101",))
        self.assertIn("DOC-101", context.messages[1]["content"])

    def test_truncation_stops_at_first_evidence_that_exceeds_budget(self) -> None:
        evidence = [
            Evidence("DOC-101", "local", "首条来源", "首条内容。"),
            Evidence("WEB-101", "web", "超长" * 1000, "网页内容。"),
            Evidence("SQL-101", "sql", "后续小来源", "后续内容。"),
        ]
        context = prepare_evidence_context(
            "研究助手",
            "研究主题：上下文压缩",
            evidence,
            token_budget=128,
        )

        self.assertEqual(
            [item.source_id for item in context.evidence],
            ["DOC-101"],
        )
        self.assertEqual(context.truncated_source_ids, ())
        self.assertEqual(
            context.omitted_source_ids,
            ("WEB-101", "SQL-101"),
        )

    def test_incremental_accumulation_truncates_last_overflowing_item_and_stops(self) -> None:
        doc = Evidence("DOC-101", "local", "本地文档", "本地基础信息。")
        web_content = "中文内容A测试B长段数据。" * 80
        web = Evidence("WEB-101", "web", "公开网页", web_content, "https://example.com/a")
        sql = Evidence("SQL-101", "sql", "结构化记录", "极短记录")

        shell_context = prepare_evidence_context(
            "研究助手",
            "研究主题：上下文截断",
            [doc, replace(web, content="")],
            token_budget=2000,
        )
        token_budget = shell_context.estimated_tokens + 40
        context = prepare_evidence_context(
            "研究助手",
            "研究主题：上下文截断",
            [doc, web, sql],
            token_budget=token_budget,
        )

        self.assertEqual([item.source_id for item in context.evidence], ["DOC-101", "WEB-101"])
        self.assertEqual(context.truncated_source_ids, ("WEB-101",))
        self.assertEqual(context.omitted_source_ids, ("SQL-101",))
        self.assertLessEqual(context.estimated_tokens, token_budget)
        self.assertEqual(context.estimated_tokens, estimate_message_tokens(context.messages))

        truncated_item = context.evidence[1]
        self.assertTrue(truncated_item.content.endswith(TRUNCATION_NOTICE))
        kept = truncated_item.content[:-len(TRUNCATION_NOTICE)]
        self.assertTrue(web_content.startswith(kept))
        self.assertGreater(len(kept), 0)
        self.assertLess(len(kept), len(web_content))

        next_user_content = context.messages[1]["content"].replace(
            truncated_item.content,
            web_content[: len(kept) + 1] + TRUNCATION_NOTICE,
            1,
        )
        next_messages = [
            context.messages[0],
            {"role": "user", "content": next_user_content},
        ]
        self.assertGreater(estimate_message_tokens(next_messages), token_budget)

    def test_drops_shell_when_shell_fits_but_truncation_notice_or_first_char_overflows(self) -> None:
        doc = Evidence("DOC-101", "local", "本地文档", "本地基础信息。")
        web_shell = Evidence("WEB-101", "web", "公开网页", "")
        shell_context = prepare_evidence_context(
            "研究助手",
            "研究主题：壳子校验",
            [doc, web_shell],
            token_budget=2000,
        )
        token_budget = shell_context.estimated_tokens + 2
        context = prepare_evidence_context(
            "研究助手",
            "研究主题：壳子校验",
            [
                doc,
                Evidence("WEB-101", "web", "公开网页", "中文正文内容" * 100),
                Evidence("SQL-101", "sql", "后续来源", "短内容"),
            ],
            token_budget=token_budget,
        )

        self.assertEqual([item.source_id for item in context.evidence], ["DOC-101"])
        self.assertEqual(context.truncated_source_ids, ())
        self.assertEqual(context.omitted_source_ids, ("WEB-101", "SQL-101"))
        self.assertLessEqual(context.estimated_tokens, token_budget)
        self.assertEqual(context.estimated_tokens, estimate_message_tokens(context.messages))

    def test_prepare_evidence_context_does_not_rebuild_messages_repeatedly(self) -> None:
        lead_items = [
            Evidence("DOC-001", "local", "本地条目1", "条目标记1：测试正文。"),
            Evidence("WEB-001", "web", "网页条目1", "条目标记W1：测试正文。", "https://example.com/1"),
            Evidence("SQL-001", "sql", "数据条目1", "条目标记S1：测试正文。"),
        ] + [
            Evidence(f"DOC-{index:03d}", "local", f"本地条目{index}", f"条目标记{index}：测试正文。")
            for index in range(2, 9)
        ]
        overflow_item = Evidence("DOC-998", "local", "超长文档", "详细证据内容。" * 200)
        tail_item = Evidence("DOC-999", "local", "尾部文档", "简短数据")

        base_context = prepare_evidence_context(
            "研究助手",
            "研究主题：多条累加",
            lead_items + [replace(overflow_item, content="")],
            token_budget=4000,
        )
        token_budget = base_context.estimated_tokens + 50
        context = prepare_evidence_context(
            "研究助手",
            "研究主题：多条累加",
            lead_items + [overflow_item, tail_item],
            token_budget=token_budget,
        )

        expected_ids = [item.source_id for item in lead_items] + ["DOC-998"]
        self.assertEqual([item.source_id for item in context.evidence], expected_ids)
        self.assertEqual(context.truncated_source_ids, ("DOC-998",))
        self.assertEqual(context.omitted_source_ids, ("DOC-999",))
        self.assertLessEqual(context.estimated_tokens, token_budget)
        self.assertEqual(context.estimated_tokens, estimate_message_tokens(context.messages))

    def test_reflection_reduces_context_after_exceeding_actual_token_budget(self) -> None:
        class Client:
            def __init__(self) -> None:
                self.prompt_lengths = iter((1500, 800))
                self.messages: List[List[Dict[str, str]]] = []
                self.output_formats: List[Optional[str]] = []

            def chat(
                self,
                messages: List[Dict[str, str]],
                output_format: Optional[str] = None,
            ) -> OllamaReply:
                self.messages.append(messages)
                self.output_formats.append(output_format)
                return OllamaReply(
                    '{"remaining_gaps":[],"follow_up_queries":[]}',
                    next(self.prompt_lengths),
                    30,
                    0,
                )

        evidence = [
            Evidence("DOC-101", "local", "模型笔记", "显存信息。" * 1500),
        ]
        client = Client()
        gaps, queries, context, _ = reflect_on_evidence_with_ollama(
            "模型性能",
            ResearchPlan("模型性能", ("显存需求", "性能指标")),
            evidence,
            client,
            token_budget=1024,
        )

        self.assertEqual(gaps, [])
        self.assertEqual(queries, [])
        self.assertEqual(client.output_formats, ["json", "json"])
        self.assertLess(
            len(client.messages[1][1]["content"]),
            len(client.messages[0][1]["content"]),
        )
        self.assertLessEqual(context.estimated_tokens, 1024)
        self.assertIn("[证据内容因上下文预算被截断]", context.messages[1]["content"])

    def test_synthesis_retries_when_local_model_returns_no_citations(self) -> None:
        class Client:
            def __init__(self) -> None:
                self.calls = 0

            def chat(self, messages, output_format=None):
                self.calls += 1
                content = "结论没有来源引用。" if self.calls == 1 else "结论来自 [DOC-101]。"
                return OllamaReply(content, 100, 20, 0)

        args = type(
            "Args",
            (),
            {
                "context_budget": 2048,
                "mock": False,
                "provider": "local",
            },
        )()
        report, evidence, tokens = _synthesize(
            "模型性能",
            [Evidence("DOC-101", "local", "显存记录", "显存为 6.6GB")],
            args,
            connection=None,
            ollama_client=Client(),
        )

        self.assertEqual(report, "结论来自 [DOC-101]。")
        self.assertEqual([item.source_id for item in evidence], ["DOC-101"])
        self.assertEqual(tokens, 100)

    def test_synthesis_citation_retry_keeps_budget_handles_zero_tokens_and_sends_feedback(self) -> None:
        class Client:
            def __init__(self) -> None:
                self.messages: List[List[Dict[str, str]]] = []
                self.replies = iter(
                    (
                        OllamaReply("结论没有来源引用。", 0, 20, 0),
                        OllamaReply("结论引用了 [DOC-999]。", 100, 20, 0),
                        OllamaReply("结论来自 [DOC-101]。", 120, 20, 0),
                    )
                )

            def chat(self, messages, output_format=None):
                self.messages.append(messages)
                return next(self.replies)

        args = type(
            "Args",
            (),
            {
                "context_budget": 512,
                "mock": False,
                "provider": "local",
            },
        )()
        client = Client()
        evidence = [
            Evidence("DOC-101", "local", "显存记录", "显存为 6.6GB"),
            Evidence("DOC-102", "local", "补充说明", "额外说明。" * 500),
        ]
        report, used_evidence, tokens = _synthesize(
            "模型性能",
            evidence,
            args,
            connection=None,
            ollama_client=client,
        )

        self.assertEqual(len(client.messages), 3)
        for sent_messages in client.messages:
            self.assertLessEqual(estimate_message_tokens(sent_messages), 512)
        self.assertIn("引用修正要求", client.messages[1][1]["content"])
        self.assertIn("来源引用", client.messages[1][1]["content"])
        self.assertIn("DOC-999", client.messages[2][1]["content"])
        self.assertEqual(report, "结论来自 [DOC-101]。")
        self.assertIn("DOC-101", [item.source_id for item in used_evidence])
        self.assertEqual(tokens, 120)

    def test_synthesis_shrinks_budget_when_actual_prompt_tokens_exceed_budget(self) -> None:
        class Client:
            def __init__(self) -> None:
                self.messages: List[List[Dict[str, str]]] = []
                self.replies = iter(
                    (
                        OllamaReply("草稿 [DOC-101]。", 1500, 20, 0),
                        OllamaReply("最终结论 [DOC-101]。", 800, 20, 0),
                    )
                )

            def chat(self, messages, output_format=None):
                self.messages.append(messages)
                return next(self.replies)

        args = type(
            "Args",
            (),
            {
                "context_budget": 1024,
                "mock": False,
                "provider": "local",
            },
        )()
        client = Client()
        report, used_evidence, tokens = _synthesize(
            "模型性能",
            [Evidence("DOC-101", "local", "模型笔记", "显存信息。" * 1500)],
            args,
            connection=None,
            ollama_client=client,
        )

        self.assertEqual(len(client.messages), 2)
        self.assertLess(
            len(client.messages[1][1]["content"]),
            len(client.messages[0][1]["content"]),
        )
        self.assertEqual(report, "最终结论 [DOC-101]。")
        self.assertEqual([item.source_id for item in used_evidence], ["DOC-101"])
        self.assertEqual(tokens, 800)

    def test_synthesis_strips_think_tags_for_openai_compatible_provider(self) -> None:
        args = type(
            "Args",
            (),
            {
                "context_budget": 2048,
                "mock": False,
                "provider": "server",
                "model": "qwen3.8:27b",
            },
        )()
        fake_response = MagicMock()
        fake_response.choices = [
            MagicMock(
                message=MagicMock(
                    content="<think>内部推理 [DOC-999]</think>正式结论 [DOC-101]。"
                )
            )
        ]
        fake_response.usage = MagicMock(prompt_tokens=321)

        with patch("openai.OpenAI") as openai_cls:
            openai_cls.return_value.chat.completions.create.return_value = fake_response
            report, used_evidence, tokens = _synthesize(
                "模型性能",
                [Evidence("DOC-101", "local", "显存记录", "显存为 6.6GB")],
                args,
                connection=("http://127.0.0.1:11435/v1", "ollama"),
            )

        self.assertEqual(report, "正式结论 [DOC-101]。")
        self.assertEqual([item.source_id for item in used_evidence], ["DOC-101"])
        self.assertEqual(tokens, 321)


class PackageCliTests(unittest.TestCase):
    def test_mock_cli_uses_web_local_and_sql_sources(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "demo_research").mkdir()
            (root / "demo_research" / "corpus.jsonl").write_text(
                json.dumps(
                    {
                        "source_id": "DOC-101",
                        "title": "qwen 模型性能",
                        "content": "qwen 模型的显存与性能数据。",
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            (root / "demo_research" / "metrics.sql").write_text(
                "CREATE TABLE model_benchmarks (model_name TEXT, score REAL);"
                "INSERT INTO model_benchmarks VALUES ('qwen-test', 91.0);",
                encoding="utf-8",
            )
            web_evidence = Evidence(
                "WEB-ABCDEF1234",
                "web",
                "公开网页结果",
                "公开来源中的 qwen 模型资料。",
                "https://example.com/qwen",
            )
            output = io.StringIO()
            with patch.dict(
                "os.environ",
                {"TAVILY_API_KEY": "test-tavily-key", "WEB_SEARCH_PROVIDER": ""},
                clear=False,
            ), patch(
                "deep_research.retrievers.TavilySearch.search",
                return_value=[web_evidence],
            ), contextlib.redirect_stdout(output):
                exit_code = main(
                    [
                        "--workspace",
                        str(root),
                        "--corpus-file",
                        "demo_research/corpus.jsonl",
                        "--db-snapshot",
                        "demo_research/metrics.sql",
                        "--query",
                        "qwen 模型性能",
                        "--mock",
                    ]
                )

            self.assertEqual(exit_code, 0)
            self.assertIn('"citation_gate_passed": true', output.getvalue())
            self.assertIn('"web": 1', output.getvalue())
            self.assertIn('"local": 1', output.getvalue())
            self.assertIn('"sql": 1', output.getvalue())

    def test_all_model_providers_default_to_tavily_web_search(self) -> None:
        with patch.dict("os.environ", {"WEB_SEARCH_PROVIDER": ""}, clear=False):
            for provider in ("local", "server", "api"):
                args = _parse_args(["--provider", provider])
                self.assertEqual(args.web_provider, "tavily")
            explicit_args = _parse_args(["--provider", "local", "--web-provider", "duckduckgo"])
            self.assertEqual(explicit_args.web_provider, "duckduckgo")


class LangGraphWorkflowTests(unittest.TestCase):
    @staticmethod
    def _create_workspace(root: Path) -> None:
        (root / "demo_research").mkdir(parents=True, exist_ok=True)
        corpus_rows = [
            {"source_id": "DOC-ALPHA", "title": "alpha 文档", "content": "alpha 模型测试信息。"},
            {"source_id": "DOC-BETA", "title": "beta 文档", "content": "beta 模型性能信息。"},
            {"source_id": "DOC-GAMMA", "title": "gamma 文档", "content": "gamma 与 delta 补充信息。"},
        ]
        (root / "demo_research" / "corpus.jsonl").write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in corpus_rows) + "\n",
            encoding="utf-8",
        )
        (root / "demo_research" / "metrics.sql").write_text(
            "CREATE TABLE model_benchmarks (model_name TEXT, score REAL);"
            "INSERT INTO model_benchmarks VALUES ('qwen-test', 91.0);",
            encoding="utf-8",
        )

    def test_send_workers_execute_in_parallel_and_merge_deterministically_despite_completion_order(self) -> None:
        class TimedWebSearch:
            def __init__(self, delays: Dict[str, float], barrier: threading.Barrier) -> None:
                self.delays = delays
                self.barrier = barrier

            def search(self, query: str, max_results: int = 5) -> List[Evidence]:
                self.barrier.wait()
                time.sleep(self.delays[query])
                tag = query.split()[0].upper()
                return [
                    Evidence(
                        source_id=f"WEB-{tag}1",
                        source_type="web",
                        title=f"{query} 网页来源",
                        content=f"{query} 的网页证据内容。",
                        url=f"https://example.com/{tag.lower()}",
                    )
                ]

        sub_queries = ("alpha 子问题", "beta 子问题", "gamma 子问题")
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            self._create_workspace(root)

            first_search = TimedWebSearch(
                {"alpha 子问题": 0.08, "beta 子问题": 0.04, "gamma 子问题": 0.0},
                threading.Barrier(3, timeout=3.0),
            )
            second_search = TimedWebSearch(
                {"alpha 子问题": 0.0, "beta 子问题": 0.04, "gamma 子问题": 0.08},
                threading.Barrier(3, timeout=3.0),
            )

            first_runtime = ResearchRuntime(
                retriever=HybridRetriever(
                    workspace_root=root,
                    corpus_file="demo_research/corpus.jsonl",
                    db_snapshot="demo_research/metrics.sql",
                    web_search=first_search,
                ),
                provider="local",
                mock=True,
                max_reflections=0,
                custom_planner=lambda topic: ResearchPlan(topic=topic, sub_queries=sub_queries),
            )
            second_runtime = ResearchRuntime(
                retriever=HybridRetriever(
                    workspace_root=root,
                    corpus_file="demo_research/corpus.jsonl",
                    db_snapshot="demo_research/metrics.sql",
                    web_search=second_search,
                ),
                provider="local",
                mock=True,
                max_reflections=0,
                custom_planner=lambda topic: ResearchPlan(topic=topic, sub_queries=sub_queries),
            )

            first = run_research_workflow(
                "并行测试",
                first_runtime,
                workspace_root=root,
                checkpoint_db=":memory:",
            )
            second = run_research_workflow(
                "并行测试",
                second_runtime,
                workspace_root=root,
                checkpoint_db=":memory:",
            )

            self.assertEqual(first.parallel_worker_runs, 3)
            self.assertEqual(second.parallel_worker_runs, 3)
            first_ids = [item.source_id for item in first.evidence]
            second_ids = [item.source_id for item in second.evidence]
            self.assertEqual(first_ids, second_ids)
            self.assertLess(first_ids.index("WEB-ALPHA1"), first_ids.index("WEB-BETA1"))
            self.assertLess(first_ids.index("WEB-BETA1"), first_ids.index("WEB-GAMMA1"))
            self.assertTrue(first.citation_gate_passed)

    def test_review_detects_conflict_and_gap_then_deepens_in_parallel_via_send(self) -> None:
        class QueryMappedWebSearch:
            def search(self, query: str, max_results: int = 5) -> List[Evidence]:
                mapping = {
                    "alpha 基础": "ALPHA",
                    "beta 对比": "BETA",
                    "gamma 实测": "GAMMA",
                    "delta 验证": "DELTA",
                }
                tag = mapping.get(query, "EXTRA")
                return [
                    Evidence(
                        source_id=f"WEB-{tag}",
                        source_type="web",
                        title=f"{query} 结果",
                        content=f"来自 {query} 的网页结论。",
                        url=f"https://example.com/{tag.lower()}",
                    )
                ]

        def reviewer(topic, plan, evidence, round_index) -> EvidenceReview:
            if round_index == 0:
                return EvidenceReview(
                    conflicts=("A 与 B 数值不一致",),
                    remaining_gaps=("缺少 gamma 实测",),
                    follow_up_queries=("gamma 实测", "delta 验证"),
                )
            return EvidenceReview(conflicts=(), remaining_gaps=(), follow_up_queries=())

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            self._create_workspace(root)
            runtime = ResearchRuntime(
                retriever=HybridRetriever(
                    workspace_root=root,
                    corpus_file="demo_research/corpus.jsonl",
                    db_snapshot="demo_research/metrics.sql",
                    web_search=QueryMappedWebSearch(),
                ),
                provider="local",
                mock=True,
                max_reflections=2,
                custom_planner=lambda topic: ResearchPlan(
                    topic=topic,
                    sub_queries=("alpha 基础", "beta 对比"),
                ),
                custom_reviewer=reviewer,
            )

            updates = []
            result = run_research_workflow(
                "冲突深挖测试",
                runtime,
                workspace_root=root,
                checkpoint_db=":memory:",
                on_update=lambda name, upd: updates.append((name, upd)),
            )

            review_updates = [upd for name, upd in updates if name == "review_evidence"]
            evidence_ids = {item.source_id for item in result.evidence}
            self.assertEqual(len(review_updates), 2)
            self.assertEqual(review_updates[0]["conflicts"], ["A 与 B 数值不一致"])
            self.assertEqual(review_updates[0]["unresolved_gaps"], ["缺少 gamma 实测"])
            self.assertEqual(review_updates[1]["conflicts"], [])
            self.assertEqual(review_updates[1]["unresolved_gaps"], [])
            self.assertEqual(result.parallel_worker_runs, 4)
            self.assertEqual(result.reflection_rounds, 2)
            self.assertEqual(result.conflicts, ())
            self.assertEqual(result.unresolved_gaps, ())
            self.assertIn("WEB-GAMMA", evidence_ids)
            self.assertIn("WEB-DELTA", evidence_ids)
            self.assertTrue(result.citation_gate_passed)

    def test_sqlite_checkpoint_persists_state_and_supports_resume(self) -> None:
        class StaticWebSearch:
            def search(self, query: str, max_results: int = 5) -> List[Evidence]:
                return [
                    Evidence(
                        source_id="WEB-CKPT01",
                        source_type="web",
                        title="持久化网页来源",
                        content="持久化检索结果内容。",
                        url="https://example.com/ckpt",
                    )
                ]

        class FailingWebSearch:
            def search(self, query: str, max_results: int = 5) -> List[Evidence]:
                raise AssertionError("从已完成检查点恢复时不应重新执行网页检索")

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            self._create_workspace(root)
            runtime = ResearchRuntime(
                retriever=HybridRetriever(
                    workspace_root=root,
                    corpus_file="demo_research/corpus.jsonl",
                    db_snapshot="demo_research/metrics.sql",
                    web_search=StaticWebSearch(),
                ),
                provider="local",
                mock=True,
                max_reflections=0,
                custom_planner=lambda topic: ResearchPlan(
                    topic=topic,
                    sub_queries=("alpha 基础", "beta 对比"),
                ),
            )
            first = run_research_workflow(
                "检查点恢复测试",
                runtime,
                workspace_root=root,
                checkpoint_db="checkpoints/state.sqlite",
                thread_id="thread-test-01",
            )

            db_file = root / "checkpoints" / "state.sqlite"
            self.assertTrue(db_file.is_file())
            self.assertFalse(first.resumed_from_checkpoint)
            self.assertGreater(first.checkpoint_count, 1)
            self.assertTrue(first.citation_gate_passed)

            resume_runtime = ResearchRuntime(
                retriever=HybridRetriever(
                    workspace_root=root,
                    corpus_file="demo_research/corpus.jsonl",
                    db_snapshot="demo_research/metrics.sql",
                    web_search=FailingWebSearch(),
                ),
                provider="local",
                mock=True,
                max_reflections=0,
            )
            resumed = run_research_workflow(
                "",
                resume_runtime,
                workspace_root=root,
                checkpoint_db="checkpoints/state.sqlite",
                thread_id="thread-test-01",
                resume=True,
            )

            self.assertTrue(resumed.resumed_from_checkpoint)
            self.assertEqual(resumed.report, first.report)
            self.assertEqual(resumed.checkpoint_count, first.checkpoint_count)
            self.assertEqual(
                [item.source_id for item in resumed.evidence],
                [item.source_id for item in first.evidence],
            )

    def test_cli_runs_langgraph_workflow_and_writes_sqlite_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            self._create_workspace(root)
            web_evidence = Evidence(
                "WEB-CLITEST01",
                "web",
                "CLI 网页结果",
                "公开来源中的 alpha 模型资料。",
                "https://example.com/cli",
            )
            first_output = io.StringIO()
            with patch.dict(
                "os.environ",
                {"TAVILY_API_KEY": "test-tavily-key", "WEB_SEARCH_PROVIDER": ""},
                clear=False,
            ), patch(
                "deep_research.retrievers.TavilySearch.search",
                return_value=[web_evidence],
            ), contextlib.redirect_stdout(first_output):
                first_code = main(
                    [
                        "--workspace",
                        str(root),
                        "--corpus-file",
                        "demo_research/corpus.jsonl",
                        "--db-snapshot",
                        "demo_research/metrics.sql",
                        "--query",
                        "alpha 模型",
                        "--checkpoint-db",
                        "checkpoints/cli.sqlite",
                        "--thread-id",
                        "cli-demo",
                        "--mock",
                    ]
                )

            first_text = first_output.getvalue()
            self.assertEqual(first_code, 0)
            self.assertIn(
                "[会话线程] thread_id=cli-demo（若中途中断，可加 --thread-id cli-demo --resume 续跑）",
                first_text,
            )
            self.assertLess(
                first_text.index("[会话线程] thread_id=cli-demo"),
                first_text.index("[研究主题]"),
            )
            self.assertTrue((root / "checkpoints" / "cli.sqlite").is_file())
            self.assertIn('"thread_id": "cli-demo"', first_text)
            self.assertIn('"checkpoint_count":', first_text)
            self.assertIn('"parallel_worker_runs": 1', first_text)
            self.assertIn('"citation_gate_passed": true', first_text)
            self.assertIn('"resumed_from_checkpoint": false', first_text)

            resume_output = io.StringIO()
            with patch.dict(
                "os.environ",
                {"TAVILY_API_KEY": "test-tavily-key", "WEB_SEARCH_PROVIDER": ""},
                clear=False,
            ), contextlib.redirect_stdout(resume_output):
                resume_code = main(
                    [
                        "--workspace",
                        str(root),
                        "--corpus-file",
                        "demo_research/corpus.jsonl",
                        "--db-snapshot",
                        "demo_research/metrics.sql",
                        "--checkpoint-db",
                        "checkpoints/cli.sqlite",
                        "--thread-id",
                        "cli-demo",
                        "--resume",
                        "--mock",
                    ]
                )

            resume_text = resume_output.getvalue()
            self.assertEqual(resume_code, 0)
            self.assertIn("[恢复检查点]", resume_text)
            self.assertIn('"resumed_from_checkpoint": true', resume_text)
            self.assertIn('"citation_gate_passed": true', resume_text)

    def test_max_concurrency_one_serializes_send_workers_and_subgraph_nodes(self) -> None:
        class CountingWebSearch:
            def __init__(self) -> None:
                self.lock = threading.Lock()
                self.active = 0
                self.peak = 0

            def search(self, query: str, max_results: int = 5) -> List[Evidence]:
                with self.lock:
                    self.active += 1
                    self.peak = max(self.peak, self.active)
                try:
                    time.sleep(0.03)
                    tag = query.split()[0].upper()
                    return [
                        Evidence(
                            source_id=f"WEB-{tag}",
                            source_type="web",
                            title=f"{query} 网页来源",
                            content=f"{query} 网页内容。",
                            url=f"https://example.com/{tag.lower()}",
                        )
                    ]
                finally:
                    with self.lock:
                        self.active -= 1

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            self._create_workspace(root)
            web_search = CountingWebSearch()
            runtime = ResearchRuntime(
                retriever=HybridRetriever(
                    workspace_root=root,
                    corpus_file="demo_research/corpus.jsonl",
                    db_snapshot="demo_research/metrics.sql",
                    web_search=web_search,
                ),
                provider="local",
                mock=True,
                max_reflections=0,
                custom_planner=lambda topic: ResearchPlan(
                    topic=topic,
                    sub_queries=("alpha 一", "beta 二", "gamma 三"),
                ),
            )
            result = run_research_workflow(
                "串行并发度限制测试",
                runtime,
                workspace_root=root,
                checkpoint_db=":memory:",
                max_concurrency=1,
            )

            self.assertEqual(web_search.peak, 1)
            self.assertEqual(result.parallel_worker_runs, 3)
            self.assertTrue(result.citation_gate_passed)

            with self.assertRaises(ValueError):
                run_research_workflow(
                    "非法并发数",
                    runtime,
                    workspace_root=root,
                    checkpoint_db=":memory:",
                    max_concurrency=0,
                )

        stderr_output = io.StringIO()
        with contextlib.redirect_stderr(stderr_output):
            invalid_code = main(["--max-concurrency", "-1"])
        self.assertEqual(invalid_code, 2)

    def test_workflow_succeeds_with_web_only_when_local_and_sql_have_no_results(
        self,
    ) -> None:
        class SingleWebSearch:
            def search(self, query: str, max_results: int = 3) -> Sequence[Evidence]:
                return (
                    Evidence(
                        source_id="WEB-1",
                        source_type="web",
                        title=f"{query} 网页资料",
                        content="Qwen2.5-72B 在 FP16 与 INT4 量化下的显存与评测对比。",
                        url="https://example.com/qwen-vram",
                    ),
                )

        class EmptyWebSearch:
            def search(self, query: str, max_results: int = 3) -> Sequence[Evidence]:
                return ()

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            corpus_path = root / "demo_research" / "corpus.jsonl"
            corpus_path.parent.mkdir(parents=True, exist_ok=True)
            corpus_path.write_text(
                json.dumps(
                    {
                        "source_id": "DOC-999",
                        "title": "Unrelated topic",
                        "content": "Unrelated local content only.",
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            sql_path = root / "demo_research" / "metrics.sql"
            sql_path.write_text(
                "CREATE TABLE model_benchmarks (model_name TEXT, accuracy REAL);\n",
                encoding="utf-8",
            )

            web_only_runtime = ResearchRuntime(
                retriever=HybridRetriever(
                    workspace_root=root,
                    corpus_file="demo_research/corpus.jsonl",
                    db_snapshot="demo_research/metrics.sql",
                    web_search=SingleWebSearch(),
                ),
                provider="local",
                mock=True,
                max_reflections=0,
                custom_planner=lambda topic: ResearchPlan(
                    topic=topic,
                    sub_queries=("Qwen 显存与性能对比",),
                ),
            )
            result = run_research_workflow(
                "纯网页研究容错",
                web_only_runtime,
                workspace_root=root,
                checkpoint_db=":memory:",
            )
            self.assertTrue(result.citation_gate_passed)
            self.assertEqual(
                {item.source_type for item in result.evidence},
                {"web"},
            )

            strict_runtime = ResearchRuntime(
                retriever=web_only_runtime.retriever,
                provider="local",
                mock=True,
                max_reflections=0,
                require_all_sources=True,
                custom_planner=web_only_runtime.custom_planner,
            )
            with self.assertRaisesRegex(RuntimeError, "本地文档没有匹配结果"):
                run_research_workflow(
                    "严格多源检查",
                    strict_runtime,
                    workspace_root=root,
                    checkpoint_db=":memory:",
                )

            empty_all_runtime = ResearchRuntime(
                retriever=HybridRetriever(
                    workspace_root=root,
                    corpus_file="demo_research/missing_corpus.jsonl",
                    db_snapshot="demo_research/missing_metrics.sql",
                    web_search=EmptyWebSearch(),
                ),
                provider="local",
                mock=True,
                max_reflections=0,
                custom_planner=web_only_runtime.custom_planner,
            )
            with self.assertRaisesRegex(
                RuntimeError,
                "未能从网页、本地文档或 SQLite 检索到任何可引用来源",
            ):
                run_research_workflow(
                    "全来源均为空",
                    empty_all_runtime,
                    workspace_root=root,
                    checkpoint_db=":memory:",
                )


if __name__ == "__main__":
    unittest.main()
