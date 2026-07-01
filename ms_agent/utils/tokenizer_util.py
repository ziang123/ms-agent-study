# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块封装 modelscope AutoTokenizer 提供 token 编解码、计数和分词能力。

为什么独立成模块：
- ms-agent 在多处需要 tokenizer：context 窗口管理、BM25 检索、文本切分等；
- 不同需求接口不同（id/字符串/计数），抽象成一个 util 类统一暴露；
- 缓存 tokenizer 实例避免重复加载（加载一次需几秒）。

架构意义：
- 与 RAG / memory / context manager 协作：负责"把文本变成 token"的底层能力；
- 默认用 Qwen3-8B tokenizer：覆盖中文最常见场景；
- segment 方法专为 BM25 设计：返回字符串 token 而非 ID，符合 BM25 算法的字符串索引需求。
"""
from typing import List, Optional, Union


class TokenizerUtil:
    """Fast tokenizer utility using modelscope AutoTokenizer.

    中文学习注释：
    封装 AutoTokenizer 的常用操作，让上层免去重复的 strip/encode/decode 处理。

    字段含义：
    - tokenizer：AutoTokenizer 实例，懒加载在 __init__ 中。

    设计取舍：
    - 不缓存多个 model_id：业务通常只用一个 tokenizer（如 Qwen3-8B）；
    - 默认 Qwen3-8B：覆盖中文场景，是 ms-agent 的常用模型；
    - 自动 strip：避免空白干扰 token 数量统计。
    """

    def __init__(self, model_id: Optional[str] = None):
        """
        Tokenizer encoding and counting utility.
        Args:
            model_id: Model ID for loading the tokenizer. Defaults to "Qwen/Qwen3-8B".

        中文学习注释：
        构造时立即加载 tokenizer（首次约几秒），后续操作零成本。
        把 import 放函数内：避免不需要 tokenizer 的代码路径强制加载 modelscope。
        """
        from modelscope import AutoTokenizer

        # 中文学习注释：默认 Qwen3-8B 是经验选择，覆盖中文 + 多模态主流场景
        model_id: str = model_id or 'Qwen/Qwen3-8B'
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

    def encode(self, content: str) -> List[int]:
        """Encode text into token IDs.

        Args:
            content: Input text string.

        Returns:
            List of token IDs.

        中文学习注释：
        空字符串短路：避免无意义的 tokenizer 调用，返回空列表。
        strip()：去除前后空白，与 count_tokens 行为一致。
        """
        if not content.strip():
            return []
        return self.tokenizer.encode(content.strip())

    def decode(self, token_ids: List[int]) -> str:
        """Decode a list of token IDs back into a natural text string.

        Args:
            token_ids: List of token IDs to decode.

        Returns:
            Decoded text string.

        中文学习注释：
        skip_special_tokens=True：去掉 [BOS]/[EOS]/[PAD] 等控制 token，
        让结果是用户可读的纯文本（用于显示 / 写盘）。
        """
        if not token_ids:
            return ''
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

    def segment(self, content: str) -> List[str]:
        """Tokenize text into a list of token strings suitable for BM25-like algorithms indexing/retrieval.

        This method returns the actual sub-word tokens as strings (e.g., ["▁Hello", "▁world"]),
        preserving token boundaries. These tokens can be directly used as terms in BM25.

        Args:
            content: Input text string.

        Returns:
            List of token strings (not IDs), ready for BM25-style processing.

        中文学习注释：
        BM25 算法要求"字符串 term"，而非 token ID，所以这里逐 token 解码。

        实现技巧：
        逐个 ID 单独 decode 以保留 token 边界（如 ▁ 表示词首空格）。
        如果一次性 decode 全部，会丢失 sub-word 边界信息，BM25 索引就不准了。

        性能考量：
        逐 ID decode 比批量 decode 慢，但对于 BM25 索引这种一次性操作可接受。
        """
        if not content.strip():
            return []

        token_ids = self.encode(content)
        # Decode each token ID individually to get its string representation
        # 中文学习注释：必须逐个 decode 以保留 sub-word 边界
        token_strings = [
            self.tokenizer.decode([tid], skip_special_tokens=True)
            for tid in token_ids
        ]
        return token_strings

    def count_tokens(self,
                     contents: Union[str, List[str]]) -> Union[int, List[int]]:
        """
        Batch count tokens for multiple texts.

        Args:
            contents: List of input text strings.

        Returns:
            List of token counts corresponding to each input text, or an integer if a single string is provided.

        中文学习注释：
        重载式接口：单字符串返回 int，列表返回 int 列表。
        典型用途：判断"context 是否会超 LLM 限制"——用 count_tokens 预估再决定是否截断。

        为什么不直接用 len(encode())：
        本方法处理空字符串、批量、自动 strip，省去调用方重复处理。
        """
        if isinstance(contents, str):
            contents = [contents]

        counts = []
        for content in contents:
            if not content.strip():
                counts.append(0)
            else:
                counts.append(len(self.tokenizer.encode(content.strip())))

        # 中文学习注释：单输入返回单值，便于调用方简单取用（不必拆 [0]）
        if len(contents) == 1:
            return counts[0]
        return counts
