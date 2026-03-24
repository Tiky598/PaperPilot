# 🧭 PaperPilot

**多智能体学术研究助手** — 输入研究主题，自动完成论文检索、阅读、分析与报告生成全流程。

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![OpenAI Agents SDK](https://img.shields.io/badge/OpenAI_Agents_SDK-0.13%2B-green)](https://github.com/openai/openai-agents-python)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## ✨ 功能特性

- **全自动研究流水线** — 一句话描述研究主题，4 个 Agent 协同完成从检索到报告
- **真正的多智能体架构** — 基于 OpenAI Agents SDK 的 handoff 机制，不是简单的 RAG
- **跨论文综合分析** — 对比多篇论文的方法、结果，识别研究空白和开放问题
- **交互式 Q&A** — 研究完成后可继续追问，基于已检索论文的语义搜索回答
- **本地向量存储** — 使用 ChromaDB 持久化存储，无需外部服务

---

## 🏗️ 系统架构

```
用户输入研究主题
       ↓
┌──────────────────────┐
│    Orchestrator      │  主 Agent：理解意图，协调流水线
│   (triage agent)     │
└──────┬───────────────┘
       │  handoff
       ├──→  SearchAgent    ──→  Arxiv API
       │     检索最相关论文
       │
       ├──→  ReaderAgent    ──→  PDF 下载 + pymupdf4llm + ChromaDB
       │     解析论文，构建向量索引
       │
       ├──→  AnalystAgent   ──→  RAG 语义检索
       │     跨论文对比，识别研究空白
       │
       └──→  WriterAgent    ──→  结构化报告生成
```

---

## 🚀 快速开始

### 1. 克隆项目

```bash
git clone https://github.com/Tiky598/PaperPilot.git
cd PaperPilot
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置 API Key

```bash
cp .env.example .env
# 编辑 .env，填入你的 OPENAI_API_KEY
```

### 4. 运行

**Web UI（推荐）：**
```bash
python app.py
# 打开浏览器访问 http://localhost:7860
```

**命令行：**
```bash
python main.py "multi-agent reinforcement learning for robotics"
```

**Demo 脚本：**
```bash
python examples/quick_start.py
```

---

## 📋 输出报告示例

```markdown
# Research Report: multi-agent reinforcement learning

## Overview
...

## Key Papers Reviewed
| # | Title | Authors | Year |
|---|-------|---------|------|
| 1 | ... | ... | 2024 |

## Main Research Directions
1. Centralized Training with Decentralized Execution (CTDE)
2. Communication-based coordination
...

## Research Gaps & Open Problems
- Limited work on sim-to-real transfer for multi-agent settings
...

## Suggested Next Steps
1. ...
```

---

## 🛠️ 技术栈

| 组件 | 技术 |
|------|------|
| Agent 框架 | [OpenAI Agents SDK](https://github.com/openai/openai-agents-python) |
| LLM | GPT-5.4 |
| 嵌入模型 | text-embedding-3-small |
| 论文检索 | [arxiv.py](https://github.com/lukasschwab/arxiv.py) |
| PDF 解析 | [pymupdf4llm](https://pymupdf.readthedocs.io/en/latest/pymupdf4llm/) |
| 向量存储 | [ChromaDB](https://www.trychroma.com/) |
| Web UI | [Gradio](https://www.gradio.app/) |

---

## 📁 项目结构

```
PaperPilot/
├── paper_pilot/
│   ├── agents/
│   │   ├── orchestrator.py   # 主编排 Agent
│   │   ├── search.py         # 论文检索 Agent
│   │   ├── reader.py         # 论文解析 Agent
│   │   ├── analyst.py        # 分析 Agent
│   │   └── writer.py         # 报告生成 Agent
│   ├── tools/
│   │   ├── arxiv_client.py   # Arxiv API 封装
│   │   ├── pdf_parser.py     # PDF 解析
│   │   └── vector_store.py   # ChromaDB 向量存储
│   ├── prompts/
│   │   └── templates.py      # Agent 系统提示词
│   └── config.py             # 配置管理
├── app.py                    # Gradio Web UI
├── main.py                   # CLI 入口
└── examples/
    └── quick_start.py        # 快速上手脚本
```

---

## ⚙️ 配置项

在 `.env` 文件中可配置：

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `OPENAI_API_KEY` | — | 必填 |
| `MAIN_MODEL` | `gpt-5.4` | 主推理模型 |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | 嵌入模型 |
| `MAX_PAPERS` | `8` | 每次检索论文数量 |
| `CHROMA_PATH` | `./data/chroma` | 向量库存储路径 |

---

## 📄 License

[MIT](LICENSE) © 2026 [Tiky598](https://github.com/Tiky598)
