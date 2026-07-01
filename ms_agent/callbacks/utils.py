# Copyright (c) ModelScope Contributors. All rights reserved.
"""
callbacks_mapping 是字符串 → Callback 子类的注册表。
LLMAgent.register_callback_from_config 通过它把 yaml 配置中的
`callbacks: [input_callback]` 字符串解析为实际类。

新增内置回调时，在此 dict 中注册即可被 yaml 直接引用，
否则用户需要自定义外部 .py 文件 + trust_remote_code=True。
"""
from ms_agent.callbacks.input_callback import InputCallback

# 注册表：当前仅含 input_callback。其它如埋点/审批等典型回调由用户自定义。
callbacks_mapping = {'input_callback': InputCallback}
