<div align="center">

# 🔬 DeepResearch-Agent

**面向复杂多跳研究的可核验深度研究智能体（Verifiable Multi-Source Deep Research Agent）**

*基于 LangGraph Map-Reduce 并行子图 · 多源混合检索 · 异构大小模型路由 · 确定性引用门禁（Citation Gate）*

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/LangGraph-Map--Reduce%20%7C%20Send()-1C3C3C?style=flat-square&logo=langchain&logoColor=white" alt="LangGraph">
  <img src="https://img.shields.io/badge/MCP-stdio%20%7C%20HTTP-000000?style=flat-square" alt="MCP Protocol">
  <img src="https://img.shields.io/badge/UI-Streamlit%20Workbench-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/LLM-Ollama%20%7C%20DeepSeek%20%7C%20OpenAI-412991?style=flat-square" alt="LLM Backends">
  <img src="https://img.shields.io/badge/Tests-37%20Passing-2EA44F?style=flat-square" alt="37 Unit Tests">
</p>

<p>
  <a href="#-为什么需要-deepresearch-agent">核心痛点对比</a> ·
  <a href="#-系统架构与状态机流转">架构流程图</a> ·
  <a href="#-六大硬核工程设计">工程设计</a> ·
  <a href="#-3-分钟快速上手">快速上手</a> ·
  <a href="#-三大使用与集成方式">工作台 / MCP / CLI</a> ·
  <a href="#-20-主题多跳基准评测">基准评测</a> ·
  <a href="docs/RESUME_STAR_GUIDE.md">简历 STAR 指南</a>
</p>

</div>

---

**DeepResearch-Agent** 是一个按生产级标准构建的多源深度研究编排引擎。面对包含多个隐含约束、跨文档比对与结构化指标核对的复杂问题，它会自动将主题拆解为独立子问题，通过 LangGraph `Send()` 并行检索**公开网页**、**本地文档（PDF / Markdown / TXT / JSONL）**与**只读结构化数据（SQLite / CSV）**，并在多轮冲突/缺口自省后交由**确定性引用门禁**核验每一条行内引用编号，彻底阻断“无依据裸答”和“虚构来源 ID”。

---

## 🎯 为什么需要 DeepResearch-Agent？

传统单轮 RAG 或通用联网聊天机器人处理多跳调研时，往往一次检索即生成，缺少自省补证与硬核验机制：

| 工程维度 | 传统单次朴素 RAG / 普通联网助手 | DeepResearch-Agent |
| :--- | :--- | :--- |
| **问题拆解与召回** | ❌ 整句一次 Top-K 检索，长问句关键词相互稀释 | ✅ `plan` 节点拆解 2–5 个正交子问题，并行子图高召回取证 |
| **多源融合能力** | ❌ 通常只查单一向量库或网页片段 | ✅ **Web（Tavily / DuckDuckGo）+ 本地文档 + 只读 SQLite / CSV** 统一编排 |
| **并发与稳定性** | ❌ 多线程返回值先到先拼，Prompt 上下文漂移 | ✅ 按 `(round_index, query_index, sub_query)` 严格排序后去重归并 |
| **跨源冲突处理** | ❌ 遇到口径矛盾强行“取折中”或盲从某一方 | ✅ `review_evidence` 显式标出 `conflicts` 并派发 `follow_up_queries` 二次核查 |
| **小模型上下文溢出** | ❌ 仅按粗略字符数截断，长中文极易静默截断 | ✅ **3 字节/token** 增量壳子裁剪 + Ollama 真实 `prompt_eval_count * 0.85` 闭环缩容 |
| **思维链污染治理** | ❌ 推理模型 `<think>` 草稿里残留候选 ID 触发误判 | ✅ 全局 `strip_think_tags()` 清洗完整块与孤立闭合标签 |
| **引用真实性保障** | ❌ 仅靠提示词约束“请附上引用”，无法拦截编造 ID | ✅ **确定性 Citation Gate** 正则求差集拦截 + 最多 3 轮定向反馈重写 |
| **长链路断点容错** | ❌ 网络超时或程序中断只能从头重跑 | ✅ `SqliteSaver` 持久化状态 + 轻量只读骨架图精确读取 `snapshot.next` 续跑 |

---

## 🏗️ 系统架构与状态机流转

引擎核心完全收敛在 [`deep_research/`](deep_research/) 包中，向上以**零重复逻辑**支撑 CLI、Streamlit 研究工作台与官方 MCP Server 三种接入层：

<p align="center">
  <img src="docs/assets/architecture.svg" alt="DeepResearch-Agent 系统架构与状态机流转图" width="100%">
</p>

---

## ⚙️ 六大硬核工程设计

1. **Map-Reduce 并发与确定性上下文归并**（[`deep_research/graph.py`](deep_research/graph.py)）
   - 外层按子问题通过 `Send()` 动态扇出，子图内 `local / web / sql` 三路同步并发，支持 `max_concurrency` 限流；归并阶段先排序再去重，保证同一输入在多线程乱序返回下得到 100% 一致的证据排序。
2. **异构大小模型分级路由（`9B` 调度 + `27B / API` 终稿综合）**（[`deep_research/graph.py`](deep_research/graph.py) · [`deep_research/cli.py`](deep_research/cli.py)）
   - 支持为 `plan / review_evidence`（占调用次数约 75% 的结构化节点）指定本机轻量模型（如 `qwen3.5:9b`），同时将终稿跨源综合单独路由到强模型（如 `qwen3.8:27b` 或云端 `deepseek-chat`），兼顾低延迟与长文综合质量。
3. **动态字节裁剪与真实 `prompt_eval_count` 闭环缩容**（[`deep_research/planner.py`](deep_research/planner.py)）
   - 先保证 `local / web / sql` 每类来源至少入模 1 条，按 `3 字节/token` 增量装配完整证据壳子；若本地 Ollama 推理后返回的实际 `prompt_eval_count` 仍超 `--context-budget`，按 `0.85` 安全系数自动缩容重排并重试，彻底杜绝静默截断。
4. **轻量只读骨架图精确读取 `snapshot.next`**（[`deep_research/checkpoints.py`](deep_research/checkpoints.py)）
   - 状态字典严格只存纯 JSON 原始结构，工具实例收口在 `ResearchRuntime`；查看历史会话状态时，编译与主图拓扑一致但零模型依赖的 `build_checkpoint_inspector_graph()` 直接读取 LangGraph 原生 `snapshot.next`，彻底摒弃不靠谱的启发式状态猜测。
5. **只读数据库沙箱与 Windows 幂等文件上传隔离**（[`deep_research/retrievers.py`](deep_research/retrievers.py) · [`streamlit_app.py`](streamlit_app.py)）
   - SQLite 强制通过 `?mode=ro` URI + `PRAGMA query_only = ON` 打开，上传的 CSV 自动按 `utf-8-sig / gb18030` 解码导入内存只读表；PDF 统一通过 `io.BytesIO` 内存流解析即时释放句柄，上传目录基于内容 SHA256 划分幂等批次，根治 Windows `WinError 5` 拒绝访问锁冲突。
6. **抗 TLS 瞬时抖动与单源优雅降级**（[`deep_research/retrievers.py`](deep_research/retrievers.py)）
   - 网页请求头显式携带 `"Connection": "close"`，并对 `ssl.SSLEOFError`、`URLError`、`429 / 5xx` 执行指数退避重试；默认允许在本地文档或 SQL 无匹配时自动降级为纯网页可追溯研究。

---

## ⚡ 3 分钟快速上手

### 环境要求

- Python **3.10+**（推荐 3.11 / 3.12 / 3.14）
- 以下任一模型后端：
  - 本机 **Ollama**（例如 `qwen3.5:9b`）
  - 远程 OpenAI 兼容推理服务（`server` 模式，如 `qwen3.8:27b`）
  - 云端 API（`api` 模式，如 **DeepSeek API** / OpenAI API）
- 可选：**Tavily API Key**（或直接使用免密钥 `--web-provider duckduckgo`）

### 第 1 步：创建虚拟环境并安装依赖

<details open>
<summary><b>Windows (PowerShell)</b></summary>

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

</details>

<details>
<summary><b>Linux / macOS (Bash)</b></summary>

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

</details>

### 第 2 步：配置 `.env` 环境变量

从模板复制配置文件并填入你自己的密钥（**切勿把 `.env` 提交到 Git**）：

```powershell
Copy-Item .env.example .env
```

```ini
LLM_PROVIDER=api
LLM_MODEL=deepseek-chat
API_BASE_URL=https://api.deepseek.com/v1
API_KEY_ENV=DEEPSEEK_API_KEY
DEEPSEEK_API_KEY=你的模型密钥
TAVILY_API_KEY=你的Tavily密钥
```

### 第 3 步：运行首次深度研究

```powershell
.\.venv\Scripts\python.exe -m deep_research.cli `
  --query "比较 qwen3.5:9b 与 qwen3.8:27b 的显存需求和部署限制，并给出 12GB 显卡建议"
```

<details>
<summary>👀 点击展开：终端流式运行日志示例</summary>

```text
[会话线程] thread_id=research-a3f8c219d0e4（若中途中断，可加 --thread-id research-a3f8c219d0e4 --resume 续跑）
[研究主题] 比较 qwen3.5:9b 与 qwen3.8:27b 的显存需求和部署限制，并给出 12GB 显卡建议
[研究计划]
  1. qwen3.5:9b 与 qwen3.8:27b 的静态权重显存及量化后基准对比
  2. 12GB 消费级显卡运行本地模型的 KV 缓存优化与上下文限制
[并行子图] 第 1 轮 子问题#1 (ThreadPoolExecutor-1_0)：... -> 命中 6 条
[并行子图] 第 1 轮 子问题#2 (ThreadPoolExecutor-1_1)：... -> 命中 7 条
[确定性合并] 去重后共有 11 条可追溯来源。
[冲突与缺口审查 1] 冲突数=1，缺口数=1，下一轮并行补证=1
[引用核验] 引用核验通过，共核验 8 个来源。
```

</details>

---

## 🧩 三大使用与集成方式

### 方式一：Streamlit 可视化研究工作台

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

| 工作台功能模块 | 工程能力说明 |
| :--- | :--- |
| **流式节点进度监控** | 基于 `st.status` + `st.empty()` 原地实时滚动输出 LangGraph 各阶段进展 |
| **多轮反思树回放** | 还原每轮子图检索明细、`conflicts` 警告、`remaining_gaps` 与派发的 `follow_up_queries` |
| **可点击引用跳转卡片** | 自动抽取报告引用的 `[DOC-xx]` / `[WEB-xx]` / `[SQL-xx]` 生成跳转按钮与正文高亮徽章 |
| **动态自定义数据源** | 侧边栏支持上传 **PDF / Markdown / TXT / CSV**，并可一键关闭内置 `demo_research/` 示例库 |
| **历史检查点与断点续跑** | 列出 SQLite 中全部历史线程，悬停显示精确 `snapshot.next` 待执行节点，支持一键续跑 |

---

### 方式二：官方 MCP Server（接入 Cursor / Claude Desktop / 外部 Agent）

[mcp_server.py](mcp_server.py) 基于官方 `mcp` SDK 自动生成 JSON Schema，暴露 **5 个强类型工具**：

| MCP 工具名称 | 核心参数 | 功能描述与安全边界 |
| :--- | :--- | :--- |
| `search_local_knowledge` | `query`, `max_results`, `corpus_file`, `local_dir` | 检索本地 JSONL / Markdown / PDF / TXT，路径受 `_safe_path` 工作区限制 |
| `search_web_sources` | `query`, `max_results`, `web_provider` | 调用 Tavily API 或 DuckDuckGo 返回可引用 `[WEB-...]` 来源 |
| `query_benchmark_sql` | `table_name`, `db_snapshot` | 以只读模式查询 SQLite 数据表或 SQL 快照 |
| `get_research_checkpoint` | `thread_id`, `checkpoint_db`, `limit` | 列出历史研究线程或返回指定线程的完整报告、反思树与 `pending_nodes` |
| `run_deep_research` | `query`, `provider`, `model`, `max_reflections`, ... | 端到端执行完整 LangGraph Map-Reduce 深度研究或断点续跑 |

<details>
<summary>🔌 展开查看：Cursor / Claude Desktop <code>mcpServers</code> 配置与 HTTP 联调命令</summary>

在宿主客户端配置文件中添加（`stdio` 模式）：

```json
{
  "mcpServers": {
    "deep-research-agent": {
      "command": "python",
      "args": ["mcp_server.py", "--transport", "stdio"],
      "cwd": "/path/to/DeepResearch-Agent"
    }
  }
}
```

或独立启动 `streamable-http` 服务端用于远程调用与 IDE 断点调试：

```powershell
.\.venv\Scripts\python.exe mcp_server.py --transport streamable-http --host 127.0.0.1 --port 8000
```

</details>

---

### 方式三：CLI 命令行与异构路由进阶

```powershell
# 1. 异构大小模型路由：本机 9B 做规划/审查，云端 API 或远程 27B 做终稿综合
.\.venv\Scripts\python.exe -m deep_research.cli `
  --provider local --model qwen3.5:9b `
  --synthesis-provider api --synthesis-model deepseek-chat `
  --max-concurrency 2 --max-reflections 2 `
  --query "分析 12GB 显卡开启 KV 缓存量化后的长上下文部署边界"

# 2. 从指定线程 ID 秒级恢复中断任务
.\.venv\Scripts\python.exe -m deep_research.cli --thread-id research-a3f8c219d0e4 --resume
```

<details>
<summary>📋 展开查看：完整 CLI 参数与预设环境变量说明表</summary>

| CLI 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--provider` | 读取 `.env` (`LLM_PROVIDER`) | 主模型来源：`local` / `server` / `api` |
| `--model` | 读取 `.env` (`LLM_MODEL`) | 规划与证据审查阶段的模型名称 |
| `--synthesis-provider` | 空（同 `--provider`） | 终稿综合阶段独立模型来源，实现异构大小模型路由 |
| `--synthesis-model` | 空（同 `--model`） | 终稿综合阶段独立模型名称（如 `qwen3.8:27b`） |
| `--web-provider` | `tavily` | 网页检索服务：`tavily` / `duckduckgo` |
| `--max-reflections` | `2` | 证据冲突与缺口审查最大补充检索轮数 |
| `--max-concurrency` | `0`（不限） | LangGraph 最大并发节点数（API 限流或调试时建议设为 `1` 或 `2`） |
| `--context-budget` | `8192` | 反思审查与终稿综合的最大输入 token 预算 |
| `--checkpoint-db` | `.deep_research/checkpoints.sqlite` | SQLite 检查点库路径（填 `:memory:` 仅使用内存） |
| `--thread-id` / `--resume` | `""` / `False` | 指定线程 ID 并从持久化检查点恢复或读取结果 |
| `--require-all-sources` | `False` | 强制要求 Web、本地文档与 SQLite 均至少命中 1 条 |

</details>

---

## 📊 20 主题多跳基准评测

项目内置了与示例数据完全隔离的多跳评测框架（[`deep_research/benchmark.py`](deep_research/benchmark.py)），在 [`benchmarks/topics_20.json`](benchmarks/topics_20.json) 的 **20 个跨源多跳主题**（覆盖 `24` 篇技术语料 + `2` 张 SQLite 结构化基准表）上，定量对比 **朴素单次 RAG**、**单模型 DeepResearch-Agent** 与 **异构路由 DeepResearch-Agent**：

| 评测维度 / 指标 | 定义与测量口径 |
| :--- | :--- |
| **主题分布（20 题）** | 显存与推理优化（5 题） · 异构模型路由与并发调度（5 题） · RAG 局限与引用门禁（5 题） · LangGraph 编排与安全工程（5 题） |
| **引用精确率（Citation Precision）** | `已核验合法引用 ID 数 / 报告去重引用 ID 总数`（无引用裸答记 `0.0%`） |
| **幻觉率（Hallucination Rate）** | `1 - 引用精确率`，联合捕获“编造不存在 ID”与“无证据支持裸答”风险 |
| **上下文召回率（Context Recall）** | `命中并进入证据池的黄金来源数 / 主题标注黄金来源总数` |
| **延迟与吞吐统计** | 精确统计单题与全集 `Mean / P50 / P95` 端到端耗时、反思轮数与并发子图次数 |

### 一键运行对比评测（支持 `--resume` 增量续测）

```powershell
# 1. 使用 .env 默认 API 模型对比「朴素单次 RAG」与「DeepResearch-Agent」（建议先 --limit 3 预检）
.\.venv\Scripts\python.exe -m deep_research.benchmark --preset api_default --limit 3
.\.venv\Scripts\python.exe -m deep_research.benchmark --preset api_default --limit 20 --resume

# 2. 本机 Ollama 9B 对比「朴素 RAG (9B)」、「DeepResearch (9B)」与「9B+API 异构路由」
.\.venv\Scripts\python.exe -m deep_research.benchmark --preset hybrid_9b_api --limit 20

# 3. 本机 9B + 远程 27B 完整三组对照（需先就绪远程推理端点）
.\.venv\Scripts\python.exe -m deep_research.benchmark --preset local_9b_27b --limit 20
```

> 运行完成后会自动生成中文 Markdown 分析报告 [`benchmarks/benchmark_report.md`](benchmarks/benchmark_report.md) 与结构化结果 [`benchmarks/benchmark_results.json`](benchmarks/benchmark_results.json)（`--mock` 自检产物会独立写入 `.deep_research/`，不会污染正式报告路径）。

---

## 📂 项目结构

```text
DeepResearch-Agent/
├── deep_research/                  # 核心研究引擎包
│   ├── graph.py                    # LangGraph Map-Reduce 主图、并发子图、异构路由与检查点骨架图
│   ├── planner.py                  # 子问题拆解、冲突/缺口审查提示词与字节预算裁剪
│   ├── retrievers.py               # Tavily/DuckDuckGo 网页检索（带 TLS 重试）、本地文档与只读 SQLite/CSV
│   ├── verifier.py                 # 确定性 Citation Gate 正则核验器
│   ├── checkpoints.py              # 检查点线程摘要、真实 snapshot.next 读取与反思树构建
│   ├── ollama.py                   # 本机 Ollama 原生客户端与 <think> 净化
│   ├── config.py                   # .env 加载与 multi-provider 连接解析
│   ├── cli.py                      # CLI 入口（python -m deep_research.cli）
│   └── benchmark.py                # 20 主题基准评测引擎与 Markdown 报告生成（python -m deep_research.benchmark）
├── streamlit_app.py                # Streamlit 可视化研究工作台
├── mcp_server.py                   # 官方 MCP 服务端（stdio / streamable-http，暴露 5 个标准工具）
├── benchmarks/                     # 20 主题多跳评测集（topics_20.json + 语料 + SQL 基准）
├── demo_research/                  # 开箱即用演示语料与基准 SQL 快照
├── docs/
│   └── RESUME_STAR_GUIDE.md        # 简历项目写法、STAR 拆解与高频面试题问答
├── tests/                          # 37 项自动化单元测试套件
├── .env.example                    # 环境变量配置模板（安全无密钥）
└── requirements.txt                # 依赖清单
```

---

## 🧪 自动化单元测试

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

| 测试模块 | 覆盖重点 |
| :--- | :--- |
| [`tests/test_research_package.py`](tests/test_research_package.py) | `Send()` 并发确定性归并、SQLite 检查点恢复、并发度限流、Token 字节裁剪与 `prompt_eval_count` 闭环缩容、`<think>` 净化、Citation Gate、TLS EOF 退避重试、单源降级 |
| [`tests/test_step5_mcp_and_ui.py`](tests/test_step5_mcp_and_ui.py) | 真实 `snapshot.next` 检查点读取、多轮反思树构建、MCP Server 5 工具注册与路径防穿越、Streamlit 唯一键隔离与 Windows 文件锁幂等上传 |
| [`tests/test_step6_benchmark.py`](tests/test_step6_benchmark.py) | 20 多跳主题与黄金来源区分度校验、9B+27B 异构模型路由分工、基准指标公式与 `--resume` 增量续测 |

---

## 🔒 安全与开源复现约定

- **凭据安全**：所有 API 密钥均从 `.env` 或环境变量读取，禁止出现在命令行参数、代码或测试夹具中（`.gitignore` 默认忽略 `.env` 与 `.deep_research/`）。
- **路径与数据库只读边界**：本地文件及上传文件统一经过 `_safe_path()` 校验防路径穿越；SQLite 默认采用 `?mode=ro` + `PRAGMA query_only = ON` 只读访问。
