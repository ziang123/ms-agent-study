"""
中文学习注释（模块概览）：
本模块是 docling 子工具集的入口，封装 IBM Docling 库做 PDF / Office 文档解析。

为什么独立成子包：
- 文档解析是 RAG 流程的关键前置步骤（PDF → 结构化 markdown）；
- Docling 比 PyPDF / pdfplumber 更擅长保留排版、表格、公式；
- 把"加载 + 切块 + 后处理 + 补丁"分散到 doc_loader / chunker / doc_postprocess / patches 四个模块，便于按需扩展。

架构意义：
- 与 mineru（另一个 PDF 解析方案）平行：可按文档类型选择最佳引擎；
- 输出统一为 ms-agent 标准的文档结构，下游 RAG 流程无需关心具体引擎。
"""
