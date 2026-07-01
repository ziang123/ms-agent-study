"""
中文学习注释（模块概览）：
本模块仅定义 ms-agent 包的版本号，是 PyPI 发布与运行时版本探查的单一来源。

为什么独立成文件：
- 单文件单行：避免 setup.py 与 __init__.py 重复维护版本号；
- 易被 setup.py 通过 exec/读文本提取版本号，不引入主包导入开销；
- 升级版本时只需修改这一行。

约定：
- 遵循 SemVer 规范（major.minor.patch）；
- 升级 minor/patch 通常不破坏向后兼容；major 升级表示有 break change。
"""
__version__ = '1.6.0'
