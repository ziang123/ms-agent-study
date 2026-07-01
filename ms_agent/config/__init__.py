# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（包概览）：
本包负责 ms-agent 的"配置加载"与"环境变量管理"。

为什么独立成包：
- 把"配置层"与"业务层"解耦：业务代码只感知 OmegaConf 的 DictConfig，不关心配置来源；
- 集中处理 yaml 加载、env 变量注入、ModelScope hub config 拉取等多源配置；
- Config + Env 两个组件形成"配置 + 运行环境"的完整描述。

架构组件：
- Config（config.py）：配置文件加载、合并、保存；支持 yaml 和 ModelScope hub；
- Env（env.py）：从环境变量读取 API key 等敏感配置，避免硬编码。

架构意义：
- 是 ms-agent 的"基础设施层"，被 agent/llm/tools 等所有上层模块依赖；
- 通过 OmegaConf.DictConfig 提供"点号访问 + 缺失字段 None"的友好 API。
"""
from .config import Config
from .env import Env
