import json
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List

from deep_research.benchmark import (
    SystemSpec,
    evaluate_report_metrics,
    load_benchmark_topics,
    run_benchmark_suite,
)
from deep_research.config import PROJECT_ROOT
from deep_research.graph import ResearchRuntime, run_research_workflow
from deep_research.ollama import OllamaReply
from deep_research.retrievers import Evidence, HybridRetriever


class Step6BenchmarkTests(unittest.TestCase):
    def test_twenty_multihop_topics_and_gold_sources_are_valid_and_discriminative(
        self,
    ) -> None:
        topics = load_benchmark_topics(PROJECT_ROOT / "benchmarks" / "topics_20.json")
        self.assertEqual(len(topics), 20)
        categories = {topic.category for topic in topics}
        self.assertEqual(len(categories), 4)

        retriever = HybridRetriever(
            workspace_root=PROJECT_ROOT,
            corpus_file="benchmarks/benchmark_corpus.jsonl",
            local_dir=None,
            db_snapshot="benchmarks/benchmark_metrics.sql",
        )
        all_local = retriever._load_documents()
        all_sql = retriever.database.search()
        available_ids = {item.source_id for item in [*all_local, *all_sql]}
        self.assertGreaterEqual(len(all_local), 24)
        self.assertEqual(len(all_sql), 2)

        naive_recalls: List[float] = []
        multihop_recalls: List[float] = []
        for topic in topics:
            gold_set = set(topic.gold_source_ids)
            self.assertGreaterEqual(len(gold_set), 3)
            self.assertTrue(
                gold_set.issubset(available_ids),
                msg=f"{topic.topic_id} 包含不存在的黄金来源：{gold_set - available_ids}",
            )
            self.assertTrue(
                any(sid.startswith("SQL-") for sid in gold_set),
                msg=f"{topic.topic_id} 应至少包含 1 个结构化 SQL 黄金来源",
            )

            naive_hits = {
                item.source_id
                for item in retriever.search_local(topic.query, max_results=2)
            }
            naive_recalls.append(len(gold_set & naive_hits) / len(gold_set))

            from deep_research.planner import create_research_plan

            plan = create_research_plan(topic.query, max_sub_queries=4)
            multi_hits = {item.source_id for item in all_sql}
            for sub_q in plan.sub_queries:
                for item in retriever.search_local(sub_q, max_results=4):
                    multi_hits.add(item.source_id)
            multihop_recalls.append(len(gold_set & multi_hits) / len(gold_set))

        self.assertGreater(
            sum(multihop_recalls) / len(multihop_recalls),
            sum(naive_recalls) / len(naive_recalls) + 0.30,
        )

    def test_heterogeneous_model_routing_uses_small_model_for_plan_review_and_large_for_synthesis(
        self,
    ) -> None:
        class _FakeSmall9BClient:
            def __init__(self) -> None:
                self.calls: List[str] = []

            def chat(
                self,
                messages: List[Dict[str, str]],
                output_format: str = "",
            ) -> OllamaReply:
                system_text = messages[0]["content"]
                if "规划助手" in system_text:
                    self.calls.append("plan")
                    return OllamaReply(
                        json.dumps(
                            {
                                "sub_queries": [
                                    "12GB 显卡 FlashAttention q8_0 KV 缓存",
                                    "9B 与 27B 异构路由延迟对比",
                                ]
                            },
                            ensure_ascii=False,
                        ),
                        prompt_eval_tokens=120,
                        completion_eval_tokens=40,
                        thinking_chars_discarded=0,
                    )
                if "证据审查员" in system_text:
                    self.calls.append("review")
                    return OllamaReply(
                        json.dumps(
                            {
                                "conflicts": [],
                                "remaining_gaps": [],
                                "follow_up_queries": [],
                            },
                            ensure_ascii=False,
                        ),
                        prompt_eval_tokens=260,
                        completion_eval_tokens=30,
                        thinking_chars_discarded=0,
                    )
                raise AssertionError("小模型不应被用于终稿综合阶段！")

        class _FakeLarge27BClient:
            def __init__(self) -> None:
                self.calls: List[str] = []

            def chat(
                self,
                messages: List[Dict[str, str]],
                output_format: str = "",
            ) -> OllamaReply:
                self.calls.append("synthesize")
                return OllamaReply(
                    "启用 q8_0 KV 缓存可节省 48% 显存 [DOC-201]，异构路由降低 52% 延迟 [DOC-207] [SQL-BENCH]。",
                    prompt_eval_tokens=680,
                    completion_eval_tokens=95,
                    thinking_chars_discarded=0,
                )

        class _EmptyWeb:
            def search(self, query: str, max_results: int = 3) -> List[Evidence]:
                return []

        small_9b = _FakeSmall9BClient()
        large_27b = _FakeLarge27BClient()
        retriever = HybridRetriever(
            workspace_root=PROJECT_ROOT,
            corpus_file="benchmarks/benchmark_corpus.jsonl",
            local_dir=None,
            db_snapshot="benchmarks/benchmark_metrics.sql",
            web_search=_EmptyWeb(),
        )
        runtime = ResearchRuntime(
            retriever=retriever,
            provider="local",
            model="qwen3.5:9b",
            ollama_client=small_9b,  # type: ignore[arg-type]
            mock=False,
            max_reflections=1,
            synthesis_provider="local",
            synthesis_model="qwen3.8:27b",
            synthesis_ollama_client=large_27b,  # type: ignore[arg-type]
        )
        result = run_research_workflow(
            "评估 12GB 显卡 KV 量化与 9B+27B 异构路由收益",
            runtime=runtime,
            workspace_root=PROJECT_ROOT,
            checkpoint_db=":memory:",
            max_concurrency=1,
        )

        self.assertEqual(small_9b.calls, ["plan", "review"])
        self.assertEqual(large_27b.calls, ["synthesize"])
        self.assertTrue(result.citation_gate_passed)
        self.assertIn("DOC-201", result.cited_source_ids)
        self.assertIn("SQL-BENCH", result.cited_source_ids)

    def test_benchmark_runner_computes_metrics_supports_resume_and_marks_mock_report(
        self,
    ) -> None:
        direct_metrics = evaluate_report_metrics(
            report="有效引用 [DOC-201]，虚构引用 [DOC-999]。",
            retrieved_source_ids=["DOC-201", "DOC-204"],
            context_source_ids=["DOC-201", "DOC-204"],
            gold_source_ids=["DOC-201", "DOC-204", "SQL-BENCH"],
            reference_facts=["有效引用", "不存在的锚点"],
        )
        self.assertAlmostEqual(direct_metrics["citation_precision"], 0.5)
        self.assertAlmostEqual(direct_metrics["hallucination_rate"], 0.5)
        self.assertAlmostEqual(direct_metrics["fabricated_citation_rate"], 0.5)
        self.assertFalse(direct_metrics["citation_gate_passed"])
        self.assertAlmostEqual(direct_metrics["context_recall"], round(2 / 3, 4))
        self.assertAlmostEqual(direct_metrics["fact_coverage"], 0.5)

        topics = load_benchmark_topics(PROJECT_ROOT / "benchmarks" / "topics_20.json")[:3]
        specs = [
            SystemSpec(
                system_id="naive_rag",
                label="朴素单次 RAG",
                kind="naive_rag",
                provider="local",
                model="qwen3.5:9b",
            ),
            SystemSpec(
                system_id="deep_research_single",
                label="DeepResearch 单模型",
                kind="deep_research",
                provider="local",
                model="qwen3.5:9b",
                max_reflections=0,
            ),
        ]

        with tempfile.TemporaryDirectory() as temporary_directory:
            temp_dir = Path(temporary_directory)
            cache_path = temp_dir / "progress.jsonl"
            report_path = temp_dir / "report.md"
            json_path = temp_dir / "results.json"

            first_run = run_benchmark_suite(
                specs=specs[:1],
                topics=topics,
                workspace_root=PROJECT_ROOT,
                mock=True,
                resume=False,
                cache_path=cache_path,
                output_report=report_path,
                output_json=json_path,
                verbose=False,
            )
            self.assertEqual(len(first_run["records"]), 3)
            initial_cache_lines = cache_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(initial_cache_lines), 3)

            resumed_run = run_benchmark_suite(
                specs=specs,
                topics=topics,
                workspace_root=PROJECT_ROOT,
                mock=True,
                resume=True,
                cache_path=cache_path,
                output_report=report_path,
                output_json=json_path,
                verbose=False,
            )
            self.assertEqual(len(resumed_run["records"]), 6)
            final_cache_lines = cache_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(final_cache_lines), 6)

            summaries = {item.system_id: item for item in resumed_run["summaries"]}
            self.assertGreater(
                summaries["deep_research_single"].mean_context_recall,
                summaries["naive_rag"].mean_context_recall,
            )
            report_text = report_path.read_text(encoding="utf-8")
            self.assertIn("--mock", report_text)
            self.assertIn("引用精确率", report_text)
            self.assertIn("上下文召回率", report_text)

        self.assertTrue((PROJECT_ROOT / "README.md").is_file())
        self.assertTrue((PROJECT_ROOT / "docs" / "RESUME_STAR_GUIDE.md").is_file())


if __name__ == "__main__":
    unittest.main()
