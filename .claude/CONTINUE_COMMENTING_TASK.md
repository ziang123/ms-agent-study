# 续延 ms_agent 注释添加任务（用于下一个会话）

## 复制下方 prompt 给 Claude 即可继续

---

我需要继续上次会话开始的工作：为 `/Users/ziang/Desktop/ms-agent-fix-skill/ms_agent/` 目录下没有详细中文注释的 Python 文件添加注释。

## 已完成的文件（不要重复处理）

### LLM 模块（9 个，全部完成）
- `ms_agent/llm/__init__.py`
- `ms_agent/llm/model_mapping.py`
- `ms_agent/llm/claude.py`
- `ms_agent/llm/modelscope_llm.py`
- `ms_agent/llm/dashscope_llm.py`
- `ms_agent/llm/deepseek_llm.py`
- `ms_agent/llm/anthropic_llm.py`
- `ms_agent/llm/openai_llm.py`
- `ms_agent/llm/openai.py`

### Capabilities 部分（4 个）
- `ms_agent/capabilities/__init__.py`
- `ms_agent/capabilities/wrappers/__init__.py`
- `ms_agent/capabilities/descriptor.py`
- `ms_agent/capabilities/async_task.py`

### Skill 部分（4 个）
- `ms_agent/skill/__init__.py`
- `ms_agent/skill/sources.py`
- `ms_agent/skill/schema.py`
- `ms_agent/skill/loader.py`

### 顶层与小型文件（10 个）
- `ms_agent/__init__.py`
- `ms_agent/version.py`
- `ms_agent/agent/__init__.py`
- `ms_agent/app/__init__.py`
- `ms_agent/callbacks/__init__.py`
- `ms_agent/config/__init__.py`
- `ms_agent/sandbox/__init__.py`
- `ms_agent/prompting/__init__.py`
- `ms_agent/cli/__init__.py`
- `ms_agent/cli/base.py`

## 关键约束（务必遵守）

**绝对不能修改任何功能代码！只能添加注释（包括 docstring 和行内注释）。**
- 不要改变任何逻辑、类型提示、导入语句、变量名
- 用 Edit 工具进行修改，不要用 Write（除非是完全空的文件）
- 添加注释时保留原有英文 docstring，紧接着追加 "中文学习注释：" 段落

## 注释格式要求（严格按照已完成文件的格式）

### 1. 模块顶部
在 `# Copyright` 后面，imports 前面，添加模块级 docstring：
```python
"""
中文学习注释（模块概览）：
本模块实现 XXX，是 ms-agent 框架中 YYY 的具体实现。

为什么独立成模块：
- 原因1
- 原因2

架构意义：
- 在整个框架中的位置
- 与其他模块的协作方式
"""
```

### 2. 类定义
保留原有英文 docstring，紧接着添加：
```python
class Foo:
    """
    原有英文 docstring 内容...

    中文学习注释：
    Foo 类负责 YYY，关键设计：
    1. 设计点1
    2. 设计点2

    字段含义：
    - field_a：作用说明
    - field_b：作用说明
    """
```

### 3. 方法/函数
```python
def method(self):
    """原有英文 docstring 保留。

    中文学习注释：
    本方法做 XXX，关键步骤：
    1. 步骤1说明（为什么这么做）
    2. 步骤2说明
    """
```

### 4. 行内注释
对关键/非显然代码行添加简短中文注释，**解释 WHY 而非 WHAT**。

## 必读：参考文件（先读这些理解格式）

1. `/Users/ziang/Desktop/ms-agent-fix-skill/ms_agent/agent/base.py` - 基本注释格式（含中文学习注释）
2. `/Users/ziang/Desktop/ms-agent-fix-skill/ms_agent/agent/runtime.py` - 简洁的中文注释样例
3. `/Users/ziang/Desktop/ms-agent-fix-skill/ms_agent/llm/anthropic_llm.py` - 复杂类的注释样例（已添加完成）
4. `/Users/ziang/Desktop/ms-agent-fix-skill/ms_agent/llm/openai_llm.py` - 大型核心文件的注释样例（已添加完成）
5. `/Users/ziang/Desktop/ms-agent-fix-skill/ms_agent/skill/loader.py` - skill 模块注释样例（已添加完成）

## 待处理文件清单（按优先级）

### 优先级 1：核心模块剩余文件

#### Capabilities wrappers（4 个）
- `ms_agent/capabilities/wrappers/web_search.py`
- `ms_agent/capabilities/wrappers/lsp_code_server.py`
- `ms_agent/capabilities/wrappers/agent_delegate.py`（428 行）
- `ms_agent/capabilities/wrappers/deep_research.py`（431 行）

#### Skill 剩余（3 个）
- `ms_agent/skill/catalog.py`（390 行）
- `ms_agent/skill/prompt_injector.py`
- `ms_agent/skill/skill_tools.py`（429 行）

#### Workflow Deep Research（4 个）
- `ms_agent/workflow/deep_research/__init__.py`
- `ms_agent/workflow/deep_research/principle.py`
- `ms_agent/workflow/deep_research/research_utils.py`
- `ms_agent/workflow/deep_research/research_workflow.py`（487 行）

### 优先级 2：Tools 模块（约 45 个）

#### Search 子目录（12 个）
- `tools/search/__init__.py`
- `tools/search/search_base.py`
- `tools/search/search_request.py`
- `tools/search/exa/__init__.py`
- `tools/search/exa/schema.py`
- `tools/search/exa/search.py`
- `tools/search/arxiv/__init__.py`
- `tools/search/arxiv/schema.py`
- `tools/search/arxiv/search.py`
- `tools/search/serpapi/__init__.py`
- `tools/search/serpapi/schema.py`
- `tools/search/serpapi/search.py`

#### 多模态生成器
- `tools/audio_generator/__init__.py`
- `tools/audio_generator/audio_gen.py`
- `tools/audio_generator/edge_tts.py`
- `tools/image_generator/__init__.py`
- `tools/image_generator/image_gen.py`
- `tools/image_generator/ds_image_gen.py`
- `tools/image_generator/google_image_gen.py`
- `tools/image_generator/ms_image_gen.py`
- `tools/video_generator/__init__.py`
- `tools/video_generator/video_gen.py`
- `tools/video_generator/ds_video_gen.py`
- `tools/docling/__init__.py`
- `tools/docling/chunker.py`
- `tools/docling/doc_loader.py`（399 行）
- `tools/docling/doc_postprocess.py`
- `tools/docling/patches.py`
- `tools/mineru/__init__.py`
- `tools/mineru/pdf_parser.py`

#### Code 与 Findata
- `tools/code/__init__.py`
- `tools/code_server/__init__.py`
- `tools/findata/__init__.py`
- `tools/findata/data_source_base.py`
- `tools/findata/baostock_source.py`（410 行）
- `tools/findata/hybrid_source.py`

#### Tools 根目录
- `tools/__init__.py`
- `tools/base.py`
- `tools/jina_reader.py`
- `tools/search_engine.py`
- `tools/todolist_tool.py`（452 行）
- `tools/split_task.py`

### 优先级 3：辅助模块（约 35 个）

#### Utils（约 13 个，markdown_converter 和 utils.py 在优先级 4）
- `utils/__init__.py`
- `utils/constants.py`
- `utils/docker_utils.py`
- `utils/logger.py`
- `utils/llm_utils.py`
- `utils/patcher.py`
- `utils/prompt.py`
- `utils/rate_limiter.py`
- `utils/stats.py`
- `utils/thread_util.py`
- `utils/tokenizer_util.py`

#### Memory / RAG / Retriever / Knowledge_search
- `memory/__init__.py`
- `memory/diversity.py`
- `memory/condenser/__init__.py`
- `memory/condenser/code_condenser.py`
- `memory/condenser/refine_condenser.py`
- `rag/__init__.py`
- `rag/utils.py`
- `rag/llama_index_rag.py`（478 行）
- `rag/extraction_manager.py`
- `retriever/__init__.py`
- `retriever/hybrid_retriever.py`（490 行）
- `knowledge_search/__init__.py`
- `knowledge_search/sirchmunk_search.py`（490 行）

#### CLI / Sandbox 等
- `cli/app.py`
- `cli/cli.py`
- `cli/run.py`
- `cli/ui.py`
- `prompting/file_resolver.py`
- `sandbox/sandbox.py`

### 优先级 4：超大型业务文件（必须最后处理）

按行数从大到小：
1. `app/fin_research.py`（3322 行）⚠️ 超大
2. `app/doc_research.py`（2435 行）⚠️ 超大
3. `utils/markdown_converter.py`（1769 行）
4. `workflow/deep_research/research_workflow_beta.py`（1155 行）
5. `tools/search/websearch_tool.py`（1124 行）
6. `tools/search/content_optimizer.py`（1101 行）
7. `tools/findata/findata_fetcher.py`（1076 行）
8. `utils/parser_utils.py`（901 行）
9. `tools/code_server/lsp_code_server.py`（888 行）
10. `tools/code/code_executor.py`（861 行）
11. `utils/utils.py`（834 行）
12. `tools/agent_tool.py`（825 行）
13. `tools/code/local_code_executor.py`（809 行）
14. `tools/findata/akshare_source.py`（716 行）

⚠️ 这些超大文件单个就可能耗尽 1 个会话的 context，建议：
- 一次会话只处理 2-3 个超大文件
- 或者拆分按"类/方法"分批处理

## 执行策略建议

1. **每次会话开始时**：用 Glob 找 `ms_agent/**/*.py`，然后用 Bash `grep -L "中文学习注释"` 找出还没处理的文件
2. **一次会话处理一个优先级**：避免上下文溢出
3. **从小到大处理**：先处理 200 行以内的文件快速增加完成数，最后处理大文件
4. **不要尝试派遣子代理**：上次会话子代理 API 一直返回 500 错误，全部手动处理更稳定
5. **完成一个目录就更新进度**：可以更新本文件标记"已完成"

## 验证命令

```bash
# 查看还有多少文件未添加 "中文学习注释" 标记
grep -L "中文学习注释" /Users/ziang/Desktop/ms-agent-fix-skill/ms_agent/**/*.py 2>/dev/null | wc -l

# 列出未添加注释的文件
grep -L "中文学习注释" /Users/ziang/Desktop/ms-agent-fix-skill/ms_agent/**/*.py 2>/dev/null

# 按文件大小排序未添加注释的文件
grep -L "中文学习注释" /Users/ziang/Desktop/ms-agent-fix-skill/ms_agent/**/*.py 2>/dev/null | xargs wc -l | sort -n
```

## 注释质量要求（高优先级，请认真遵守）

每个新增的中文注释应该：
1. **解释 WHY 而非 WHAT**：避免"调用 X 函数"这种废话，要说"为什么调用 X 函数"
2. **结合架构上下文**：说明该模块/类/方法在整个 ms-agent 框架中的位置
3. **指出关键设计权衡**：如"为什么用 Singleton"、"为什么这里要 deepcopy"等
4. **教学价值**：让一个不熟悉项目的工程师能从注释中学到东西
5. **简洁但充分**：不要为凑字数而废话，但要把关键信息说清楚

参考已完成文件（如 `llm/openai_llm.py`, `skill/loader.py`, `capabilities/async_task.py`），它们的注释长度和质量是基准线。

---

请先读 1-2 个参考文件理解格式，然后从优先级 1 的文件开始处理。每完成 5 个文件简要汇报一次进度。
