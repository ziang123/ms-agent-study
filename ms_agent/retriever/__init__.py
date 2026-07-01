"""
中文学习注释（模块概览）：
本模块是 retriever 子系统的占位入口，实现"从向量库 / 索引中召回相关内容"的能力。

为什么独立成 retriever 子包：
- 与 RAG 流程解耦：rag 模块负责"问 + 答"，retriever 只负责"召回"；
- 不同业务可能用不同检索策略（向量、关键词、混合），统一抽象在此包；
- 当前主要实现是 hybrid_retriever（混合检索），未来可扩展更多策略。

架构意义：
- retriever 是 RAG 链路中的"召回层"，与"理解层"（embedding）、"生成层"（LLM）解耦；
- 子模块按需导入：避免在包初始化时引入重型依赖（如 faiss / sentence-transformers）。
"""
