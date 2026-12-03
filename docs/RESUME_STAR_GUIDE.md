# DeepResearch-Agent 简历 STAR 材料与高频面试指南

> **使用说明**：本文档整理了可直接粘贴进简历的项目经历（分 3 种岗位侧重篇幅）、完整 STAR 拆解以及 Step 1–Step 6 全链路高频技术追问答法。运行完 `python -m deep_research.benchmark` 获得本机 20 主题实测报告（`benchmarks/benchmark_report.md`）后，将下方 `{待填入实测值}` 替换为你机器上的真实评测结果即可定稿。

---

## 一、简历项目经历写法（三选一）

### 版本 A：通用大模型应用 / AI Agent 工程师（推荐，5 条要点）

**DeepResearch-Agent：多源可核验深度研究智能体** | Python, LangGraph, Ollama, SQLite, MCP, Streamlit
- **并行研究状态图编排**：基于 LangGraph `StateGraph` 与 `Send()` API 构建 Map-Reduce 动态扇出工作流，支持子问题规划、本地文档（Markdown/PDF/JSONL）+ 公开网页（Tavily API）+ 只读结构化数据（SQLite/CSV）并发检索、跨源冲突/缺口审查与迭代补证；通过 `(round_index, query_index)` 确定性归并消除多线程乱序导致的上下文漂移。
- **异构模型路由与长上下文压缩**：设计轻量模型（`qwen3.5:9b`）负责规划与证据审查、强推理模型（`qwen3.8:27b` / DeepSeek API）负责终稿综合的分级路由架构；实现 `3 字节/token` 增量证据裁剪与推理引擎真实 `prompt_eval_count` 闭环缩容，并剥离 `<think>` 思维链草稿防止结构化解析与引用核验污染。
- **确定性引用门禁（Citation Gate）防幻觉**：构建正则引用核验闭环，强制比对生成正文中的 `[DOC-xx]`/`[WEB-xx]`/`[SQL-xx]` 与真实入模证据集，自动拦截未核验引用并注入修正提示打回重写，结合数据隔离系统提示词抵御间接提示注入。
- **持久化检查点与多端协议暴露**：基于 `SqliteSaver` 纯 JSON 状态序列化与轻量只读骨架图精确读取 `snapshot.next` 实现跨进程 `--resume` 断点恢复；封装官方 MCP Server（支持 `stdio` 与 `streamable-http`）及 Streamlit 可视化研究工作台（支持反思树回放与 SHA256 内容指纹幂等资料上传）。
- **20 主题多跳基准评测验证**：自建涵盖 4 大工程领域的 20 主题多跳评测集对比朴素单次 RAG，上下文召回率由 `{朴素RAG召回率}` 提升至 `{Agent召回率}`，引用精确率达 `{Agent引用精确率}`（幻觉率降至 `{Agent幻觉率}`），异构路由平均端到端延迟 `{路由平均延迟}s`。

---

### 版本 B：精简版（适合一页纸简历空间紧凑场景，3 条要点）

**DeepResearch-Agent：基于 LangGraph 与 MCP 的多源可核验深度研究系统**
- 基于 **LangGraph `Send()` Map-Reduce 子图 + `SqliteSaver`** 实现子问题拆解、网页/PDF/Markdown/只读 SQLite 并发混合检索与冲突缺口迭代补证，通过确定性排序归并与真实 `snapshot.next` 检查点支持跨进程断点续跑。
- 针对本地 `9B/27B` 模型落地痛点，实现 **`<think>` 思维链清洗、字节预算 + 真实 `prompt_eval_count` 动态缩容、大小模型异构路由** 以及 **确定性 Citation Gate 引用核验打回重试闭环**，消除虚构引用 ID。
- 通过官方 **MCP 协议**（`stdio`/`streamable-http`）向外部 IDE/Agent 暴露 5 项检索与研究工具，配套 Streamlit 可视化工作台；在 20 个多跳主题基准测试中相比朴素单次 RAG 将上下文召回率由 `{朴素RAG召回率}` 提升至 `{Agent召回率}`，引用精确率达 `{Agent引用精确率}`。

---

### 版本 C：偏后端工程与系统可靠性岗位侧重

**DeepResearch-Agent：高可靠多源研究编排引擎与 MCP 工具服务**
- **架构解耦与多端接入**：将核心检索与状态机沉淀为独立 `deep_research` 包，向上无重复逻辑支撑 CLI、Streamlit 实时流式工作台及官方 MCP Server（5 个强类型 Schema 工具 + `_safe_path` 路径穿越沙箱）。
- **容错、并发与存储安全**：实现 LangGraph `max_concurrency` 限流控制、HTTPS 短连接隔离与瞬时 TLS EOF/`429` 指数退避重试；SQLite 采用 `?mode=ro` URI 与 `PRAGMA query_only = ON` 双重只读保护，Windows 上传目录采用 `BytesIO` 无锁解析与内容哈希批次隔离规避 `WinError 5` 句柄冲突。
- **可复现量化评测闭环**：构建支持增量落盘与 `--resume` 续测的 20 主题多跳评测框架，系统量化对比朴素单次 RAG 与单模型/异构路由 Agent 的引用精确率（`{Agent引用精确率}`）、幻觉率（`{Agent幻觉率}`）、召回率（`{Agent召回率}`）与 P95 延迟（`{Agent_P95延迟}s`），配套 30+ 项自动化单元测试覆盖。

---

## 二、完整 STAR 法则口述框架（面试自我介绍/项目展开 3 分钟稿）

### 1. Situation（背景与痛点）
在复杂技术调研与企业知识问答中，传统的单次朴素 RAG 面临三个明显瓶颈：一是复合长问题单次 Top-K 检索关键词被稀释，跨文档与结构化 SQL 数据的多跳召回率很低；二是不同来源常出现数值或结论矛盾，单次生成无法主动核查缺口；三是中小参数本地模型容易产生近三成的虚假文档引用，或者被 `<think>` 思维链污染输出。

### 2. Task（目标）
我设计并独立实现了一个生产级开源工程 **DeepResearch-Agent**，目标是在支持本机轻量模型（`qwen3.5:9b`）、远程大容量模型（`qwen3.8:27b`）与云端 API（DeepSeek）自由切换或异构路由的前提下，实现**多源并行检索、自动反思补证、跨进程断点恢复、100% 拦截虚构引用 ID**，并同时提供可视化工作台与标准 MCP 服务。

### 3. Action（核心工程拆解——面试官最看重的 5 个细节）
1. **LangGraph Map-Reduce 确定性编排**：用 `plan` 节点拆出 2–5 个子问题，通过条件边返回 `Send("research_worker", ...)` 动态并发跑三源取证子图（本地文档、网页 API、只读 SQLite/CSV）；为了解决多线程完成先后不确定导致的 Prompt 漂移，在 `merge_evidence` 强制按 `(round_index, query_index, sub_query)` 排序后再按 `source_id` 去重。
2. **证据冲突/缺口审查闭环**：`review_evidence` 节点识别 `conflicts` 和 `remaining_gaps`，输出专门改写后的 `follow_up_queries`（去重已执行查询、限制轮数上限）回流子图二次补证；达到轮数上限仍未消除的冲突不强行平均抹平，而是显式注入综合提示词并列呈现各方前提。
3. **本地模型上下文预算与 `<think>` 治理**：先用 `strip_think_tags` 剥离思维链草稿防止草稿里的候选编号误触门禁；再按 `3 字节/token` 增量装配完整证据壳子，若 Ollama 返回的真实 `prompt_eval_count` 超出预算则乘以 `0.85` 安全系数自动缩容重算。
4. **大小模型异构路由与确定性 Citation Gate**：支持把占调用次数大头的规划和审查交给本机 9B 模型，仅将最后一次高难度多跳综合交给 27B 或云端强模型；输出后经 `verify_citations` 正则提取所有引用 ID 与入模证据求差集，发现无引用或虚构 ID 立即附带精确纠错信息打回重写。
5. **工程健壮性与标准化交付**：State 只存纯 JSON 结构以兼容 `SqliteSaver` 持久化，并用只读骨架图读取真实 `snapshot.next`；构建 Streamlit 工作台（解决 rerun 重复组件 key 与 Windows `WinError 5` 文件锁问题）和双模式 MCP Server。

### 4. Result（量化成果）
- 全仓通过 **37 项自动化单元测试**，并完成真实多轮长链路验证（单次复杂主题可稳定完成 13 次并行子图调度、30+ 条跨源证据去重与秒级检查点恢复）。
- 在自建 **20 个多跳主题基准测试**中，相比朴素单次 RAG，DeepResearch-Agent 将多跳上下文召回率从 `{朴素RAG召回率}` 提升至 `{Agent召回率}`，引用精确率达到 `{Agent引用精确率}`，并通过异构路由将端到端延迟控制在 `{路由平均延迟}s`。

---

## 三、高频面试深挖问答（Q&A）

### Q1：你的 Citation Gate 引用核验通过了，就代表绝对没有幻觉吗？它的边界在哪？
- **诚实且专业的回答**：不是绝对零事实幻觉。确定性正则 Citation Gate 解决的是**“来源可追溯性（Source Attributability）”**——它能 100% 拦截模型凭空捏造不存在的 `[DOC-999]` 或未检索就裸答；但如果模型引用了真实存在的 `[DOC-201]`，却把文中的 `48%` 抄成了 `84%`（即**张冠李戴 / 数值篡改**），纯 ID 集合核验是放行的。
- **后续演进方案**：线上高敏场景会在正则门禁之后再加一层轻量级 **NLI（自然语言推理蕴含模型，如 DeBERTa-NLI 或小模型逐句忠实度打分）**，对每个带引用的句子检验 `Premise(证据原文) -> Hypothesis(报告单句)` 是否满足 Entailment。

### Q2：LangGraph `Send()` 并发跑多个子图时，为什么会遇到非确定性问题？你怎么解决的？
- 多线程下网络快慢不一，子问题 #3 可能比子问题 #1 先返回，通过 `Annotated[List, operator.add]` 汇聚到 `worker_outputs` 列表里的顺序每次运行都不一样。如果直接送进大模型，同一批证据顺序不同会导致注意力权重变化（Lost-in-the-Middle）甚至预算截断保留的证据集合都不一样。
- 因此每个子图输出显式携带 `(round_index, query_index, sub_query)`，在 `merge_evidence_node` 先按该三元组严格排序，再按 `source_id` 保序去重，保证无论线程怎么抢跑，最终证据序列 100% 确定性一致。

### Q3：为什么 `ResearchRuntime` 不放进 `ResearchGraphState` 里？
- `SqliteSaver` 每跑完一个 superstep 都要把 `State` 序列化落盘到 SQLite。`HybridRetriever`、数据库连接、`OllamaChatClient` 包含网络连接、锁或环境变量读取出的 API Key，既不可 JSON 序列化，也绝不能把敏感凭据落盘进 `.sqlite` 文件。把纯数据状态放 `State`、把无状态工具依赖放 `ResearchRuntime` 通过闭包注入节点，才能同时保证安全与跨进程 `--resume` 可用。

### Q4：如果把这个项目作为正式多租户 SaaS 产品上线，本地写死的语料和 SQLite 该怎么演进？
- **文档侧**：从本地文件扫描升级为对象存储（S3/MinIO）+ 异步结构化分块入库 + **PostgreSQL（`pgvector` 稠密向量 + 全文 BM25 双路召回）+ `bge-reranker` 交叉重排**，且在数据库 `WHERE` 层强制绑定 `tenant_id` 权限硬隔离。
- **结构化数据侧**：不把全表读进 Prompt，而是向模型提供表 Schema，采用 **受控 Text-to-SQL + `sqlglot` AST 静态白名单校验**（强制单条 `SELECT`、拦截 DDL/DML、自动追加 `LIMIT` 与 `statement_timeout`），或将核心报表封装为只读参数化 MCP 工具。
- **编排状态侧**：将 `SqliteSaver` 替换为 `PostgresSaver`，配合后台任务队列与 SSE 流式推送支撑多用户并发长任务。
