"""
中文学习注释（模块概览）：
本模块提供 Docker 守护进程的可用性检测，是 sandbox 子系统的前置检查工具。

为什么独立成模块：
- 沙箱执行依赖 Docker，但 Docker 可能未安装或未启动；
- 把"是否可用"的探测封装为独立函数，让多个调用方共享同一逻辑；
- 探测失败时静默返回 False 而非抛异常，便于上层做降级（如改用本地执行）。
"""


def is_docker_daemon_running():
    """
    Check if the Docker daemon is running.

    中文学习注释：
    通过 docker SDK 的 ping API 探测 Docker 守护进程是否在跑。

    设计要点：
    - import docker 放函数内：避免模块导入期触发 docker 库的连锁 import（如果用户不用 sandbox 也能正常 import 此模块）；
    - 任何异常都包装为 False：常见失败包括 docker 未装、daemon 未启、socket 权限不对；
    - 不打 log：探测函数应该静默，由调用方决定是否记录失败。
    """
    import docker

    try:
        client = docker.from_env()
        client.ping()
        return True
    except Exception:
        # 故意吞掉所有异常：探测函数返回 bool 即可，由调用方决定如何处理
        return False
