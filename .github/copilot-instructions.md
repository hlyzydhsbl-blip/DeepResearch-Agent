# DeepResearch-Agent 工程学习进度追踪

**沟通语言与交互文案：**默认使用中文回复。所有面向用户生成的提示、标题、终端任务说明、命令行帮助和错误信息都必须使用中文，除非用户另行要求。尤其不要把工具调用的可见任务标题写成英文。

此文件是本项目的持久指令，后续在本项目开启的新会话也应遵守；VS Code 自身的固定界面文字（例如审批按钮）不受此文件控制。

**工程标准与教学方式：**把本项目当作面向 GitHub 公开发布和他人复现的正式工程来实现，一切开发严格按照正常职业程序员的生产级标准推进，禁止写 Demo/玩具式凑合代码（如用简陋近似或硬编码应付本应使用标准库、真实分词器或官方接口的场景；若确有阶段性简化需求，必须先说明与生产标准的差异并征得用户同意）。要求清晰模块边界、可复现依赖与配置、密钥安全、明确错误处理、针对真实行为的端到端验收和必要文档。用户是学习者；解释时用中文、循序渐进地讲清设计原因、术语和调试步骤，不默认用户已熟悉工程约定，也不把 mock 验证说成真实服务验收。同步遵循根目录 `AGENTS.md` 中的工程开发准则。

**调试配置：**稳定的项目运行场景应使用固定入口、解释器、工作目录、参数和环境配置的具名 launch profile；“当前文件”配置只用于临时探索。使用 `program` 启动脚本，使用 `module` 启动包入口。解释或排查断点时，先确认当前选择的 launch profile 实际启动了包含断点的文件或模块。

在本项目开发、选择下一项工程任务、验证本机终端结果或准备简历/面试材料时，均遵循以下流程。

## 协作约定

严格一次推进一个步骤。用户未在本机运行当前步骤并确认输出符合通过标准前，不得开始下一步。

每个步骤都要：
1. 说明本步骤的单一目标，以及为什么单次 RAG 或基础网页聊天机器人不足以解决该问题。
2. 只提供或实现本步骤所需的模块化代码。
3. 给出可直接复制运行的 PowerShell 验证命令和明确的通过标准。
4. 等待用户提供本机输出；不能只因代码已修改就标记完成。
5. 收到符合标准的确认后，将步骤标记为 `[x]`，补充面试答辩要点，再解锁下一步。

不要使用日、周等日历标签，只称为 Step 1 至 Step 6。本进度追踪与任何生物信息学项目追踪分开维护。

## 项目进度

- [x] **Step 1：迭代规划、混合检索与引用门禁核心**（`day1_native_react_agent.py`）
  - 构建并验证单文件五工具核心：`plan_research_outline`、`search_knowledge_base`、`query_metrics_db`、`reflect_on_evidence` 和 `verify_and_publish_report`，并用确定性规则拦截虚构引用。
  - 支持通过 `--provider local|server|api` 选择模型来源；远程地址使用 `SERVER_LLM_BASE_URL` 或 `--base-url` 配置；API 密钥只从环境变量读取。
  - 默认通过项目根目录 `.env` 使用 DeepSeek；填写 `DEEPSEEK_API_KEY` 后，可不传 provider/model 参数直接运行。
  - 通过标准：运行 `.\.venv\Scripts\python.exe day1_native_react_agent.py --setup-demo --mock`（或实时运行 `--model qwen3.5:9b`），输出 `citation_gate_passed: true` 和 `hallucinated_citations_blocked: 1`。
  - 面试要点：深度研究不是一次检索后直接生成，而是规划子问题、混合检索、反思证据缺口并迭代补证，最后用确定性引用门禁拦截幻觉；模型后端可在本机、教师服务器和 DeepSeek API 间切换。
- [x] **Step 2：多文件包重构与真实网页/本地混合检索**（`deep_research/`）
  - 拆分为 `planner.py`、`retrievers.py`、`verifier.py` 和 `cli.py`；接入公开网页搜索，以及本地 Markdown/PDF 和 SQLite 数据源。
  - 通过标准：自动化测试通过；真实 DeepSeek 运行的 `web`、`local`、`sql` 来源数均非零，且 `citation_gate_passed: true`（已确认分别为 3、3、1）。
  - 面试要点：先从公开网页、本地文档和结构化 SQL 来源搜集可追溯证据，再交给模型综合，并用来源 ID 门禁核验引用；来源 ID 存在不等于事实已被证据支持。
- [x] **Step 3：接入本地大模型与上下文压缩**
  - 接入本机 Ollama 模型 `qwen3.5:9b` 和 `qwen3.8:27b`；处理 `<think>` 内容，并为长链路研究按 token 预算压缩上下文。
  - 通过标准：本机实时运行 `qwen3.5:9b`，能拆解复杂问题、反思并补足证据缺口，最终通过引用门禁。
  - 面试要点：本地 9B/27B 模型落地需要解决思维链 `<think>` 污染结构化输出与引用核验、长链路多轮证据撑爆上下文窗口（增量字节裁剪 + 推理引擎真实 `prompt_eval_count` 闭环缩容），以及引用门禁失败后的定向修正重试。
- [x] **Step 4：使用 LangGraph 构建 Map-Reduce 并行子图和检查点**
  - 实现 Planner -> 使用 `Send()` 并行运行研究子图 -> 冲突/缺口审查 -> 迭代深挖或综合，并使用 SQLite 保存检查点。
  - 通过标准：多个子问题在并行子图中运行，并能以确定性方式合并结果（已通过真实运行 `research-0d1d822e9125` 验证：7 个并发线程完成 13 次并行子图执行、3 轮冲突/缺口审查、37 条去重来源 `web=33/local=3/sql=1`、保存 14 个状态历史检查点、`citation_gate_passed: true` 核验 12 个引用来源，并实测 `--resume` 秒级恢复通过）。
  - 面试要点：LangGraph 通过条件边返回 `Send()` 列表动态扇出多个编译后的研究子图实现 Map-Reduce 并发；为消除并发完成乱序导致的上下文漂移，归并节点按 `(round_index, query_index, sub_query)` 确定性排序再按 `source_id` 去重；状态中仅存纯 JSON 原始结构以确保 `SqliteSaver` 检查点可跨进程稳定序列化与 `--resume` 断点恢复。
- [x] **Step 5：MCP 服务与 Streamlit 研究工作台**
  - 通过 `mcp_server.py` 暴露混合检索和 SQL 基准工具；构建 Streamlit 界面展示 Agent 进度、反思树和可点击的 `[DOC-xx]` 来源卡片。
  - 通过标准：网页界面和 MCP 服务可在本机端到端运行（已通过本机 Streamlit 实时进度/引用跳转/来源卡片调试及 MCP 服务 5 工具联调验收）。
  - 面试要点：核心研究引擎（`deep_research/`）与多接入层（CLI / Streamlit UI / MCP Server）解耦；基于官方 `mcp` Python SDK 通过 `@server.tool()` 自动生成 JSON Schema，同时支持 `stdio`（供 Cursor/Claude Desktop 等客户端子进程挂载）和 `streamable-http`（支持远程调用与本地 HTTP 断点调试）双传输模式，并对路径参数实施工作区安全隔离；Streamlit 侧通过 `on_update` 回调配合 `st.status`/`st.empty()` 实现节点级流式进度，结合 SQLite 检查点历史还原多轮反思树，并针对 Streamlit 整页 rerun 与多标签页并行渲染特点按区域+线程 ID 隔离控件 `key` 防止重复键冲突。
- [ ] **Step 6：20 个主题的基准测试与简历材料整理**
  - 在 20 个多跳主题上比较朴素单次 RAG 与 DeepResearch-Agent（9B 及 9B+27B 路由），测量引用精确率、幻觉率、上下文召回率和延迟。
  - 通过标准：产出基准报告、GitHub README 和 STAR 简历要点。

## 后续完善清单（可选优化）

- [x] **精确检查点待执行节点读取**：将 `deep_research/checkpoints.py` 中的 `_infer_pending_nodes` 启发式估算替换为轻量只读图调用 LangGraph 真实 `snapshot.next`，使列表展示的 `pending_nodes` 与真实 `--resume` 调度 100% 一致。
- [x] **动态数据源上传与开关（方案 A）**：在 `streamlit_app.py` 侧边栏支持上传自定义 PDF / Markdown / CSV（配合只读查询）以及开关默认 `demo_research/` 示例库，让工作台脱离写死示例数据直接用于个人真实文档研究。

