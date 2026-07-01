"""
本模块定义沙盒执行环境的接口与 ms-enclave 实现，让 ms-agent 能安全运行 LLM 生成的代码。

为什么独立成模块：
- LLM 生成的代码可能不安全（如 rm -rf、网络攻击代码），不能直接在主环境执行；
- 沙盒提供"隔离 + 资源限制 + 文件挂载"能力，让代码在受控环境运行；
- 抽象基类 Sandbox + 具体实现 EnclaveSandbox：未来可扩展其他沙盒后端（如 Firecracker、gVisor）。

架构意义：
- 在 ms-agent 工具体系中位于：Sandbox（抽象基类）→ EnclaveSandbox（基于 ms-enclave 的实现）；
- 与 LocalCodeExecutor 等执行器配对：执行器决定"何时执行"，沙盒决定"在哪执行"；
- 通过 ms-enclave 的 Docker 沙盒，实现进程级隔离 + 内存限制 + 文件挂载。

关键设计：
- 同步/异步双 API：Python 代码可能在 sync 或 async 上下文调用，提供两种入口；
- volumes 挂载：让用户传入文件给沙盒（如代码 + 数据），结果可写回宿主机；
- 三类工具：python_executor / file_operation / shell_executor，覆盖大多数代码执行需求。
"""
import uuid
from typing import Any, Dict, List, Union

from ms_agent.utils.utils import install_package, logger


class Sandbox:
    """
    Base class for sandbox environments.

    沙盒的抽象基类。两个抽象方法（async/sync）刻意都是空实现而非 NotImplementedError：
    让基类可以独立实例化用于"占位"或"NoOp 沙盒"测试场景。
    生产实现（EnclaveSandbox）会重写这两个方法。
    """

    def __init__(self):
        ...

    async def async_execute(self, *args, **kwargs):
        """
        Asynchronously execute code or commands within the sandbox.
        """
        ...

    def execute(self, *args, **kwargs):
        """
        Synchronously execute code or commands within the sandbox.
        """
        ...


class EnclaveSandbox(Sandbox):
    """
    A sandbox environment for securely executing code and commands based on `ms-enclave`.

    See `https://github.com/modelscope/ms-enclave`

    基于 ms-enclave 的 Docker 沙盒实现。

    设计要点：
    1. 构造期 install_package：自动安装 ms-enclave，按需依赖；
    2. tools_config 同时注册三个工具：避免每次调用都重新创建工具配置；
    3. volumes 灵活挂载：支持 ro/rw 模式，让宿主机文件能进出沙盒；
    4. 默认 image=python:3.11-slim：覆盖大多数 Python 代码执行需求；
    5. memory_limit=512m：默认 512MB，平衡容量与资源占用。

    适用场景：
    - LLM 生成的代码评估/运行；
    - 数据分析任务（pandas、numpy 等需要执行环境）；
    - 需要 pip install 自定义包的场景。
    """

    def __init__(self, **kwargs):
        """
        Initialize the EnclaveSandbox with optional configuration parameters.

        Args:
            **kwargs: Optional configuration parameters for the sandbox.
                - image (str): Docker image to use for the sandbox. Default is 'python:3.11-slim'.
                - memory_limit (str): Memory limit for the sandbox container. Default is '512m'.
                - volumes (list): List of tuples specifying host and container directory mounts in the form
                                  [(host_path, container_path, mode), ...] where mode is 'ro' or 'rw'.

    
        构造期的关键步骤：
        1. _init() 安装 ms-enclave + docker extras；
        2. 把 volumes 列表转换为 docker SDK 期望的字典格式；
        3. 用 DockerSandboxConfig 构造实际配置（mute kwargs.pop 避免参数泄漏）；
        4. tools_config 默认开启三个工具（python_executor/file_operation/shell_executor）。
        """
        super().__init__()
        self._init()

        from ms_enclave.sandbox import SandboxConfig, DockerSandboxConfig

        # Mount host directories into the sandbox container if provided
        # 中文学习注释：把列表形式的 volumes 转换为 docker SDK 接受的字典格式。
        _volumes = kwargs.pop('volumes', None) or []
        self.volume_dict: Dict[str, Dict[str, str]] = {}
        if _volumes:
            for host_path, container_path, mode in _volumes:
                host_path = str(host_path)
                container_path = str(container_path)
                self.volume_dict[host_path] = {
                    'bind': container_path,
                    'mode': mode  # 'ro'：只读，常用于代码挂载；'rw'：读写，用于结果输出。
                }

        self.sandbox_config: SandboxConfig = DockerSandboxConfig(
            image=kwargs.pop('image', None) or 'python:3.11-slim',  # slim 镜像：体积小，启动快。
            memory_limit=kwargs.pop('memory_limit', None) or '512m',
            tools_config={
                'python_executor': {},
                'file_operation': {},
                'shell_executor': {}
            },
            volumes=self.volume_dict,
        )

    @staticmethod
    def _init():
        """
        Initialize the sandbox environment by ensuring the `ms-enclave` package is installed.

        Raises:
            Exception: If the installation of `ms-enclave` fails.

    
        安装 ms-enclave 及其 docker extras。

        关键设计：
        - import_name='ms_enclave'：包名带连字符（ms-enclave）但 import 名是下划线（ms_enclave），需要分别指定；
        - extend_module='docker'：让 install_package 安装 ms-enclave[docker] 这种 extras。
        """
        logger.info('Installing ms-enclave package...')
        try:
            install_package(
                package_name='ms-enclave',
                import_name='ms_enclave',
                extend_module='docker')
        except Exception as e:
            raise e

    async def async_execute(self,
                            python_code: Union[str, List[str]] = None,
                            shell_command: Union[str, List[str]] = None,
                            requirements: List[str] = None) -> Dict[str, Any]:
        """
        Asynchronously execute Python code and shell commands within the sandbox.

        Args:
            python_code (Union[str, List[str]]): Python code snippet(s) to execute.
                e.g. "print('Hello World')", or ["print('Hello World')", "x = 5; print(x)"]
            shell_command (Union[str, List[str]]): Shell command(s) to execute.
                e.g. "ls -al /data", or ["ls -al /data", "echo 'Hello World'"]
            requirements (List[str]): List of Python packages to install before execution.

        Returns:
            Dict[str, Any]: A dictionary containing the results of the executions.
                e.g.
                {
                    'python_executor': [
                        {
                            'output': 'Hello World\n',
                            'error': '',
                            'status': 0
                        },
                        ...
                    ],
                    'shell_executor': [
                        {
                            'output': 'total 0\n-rw-r--r--  1 user  staff  0 Jan 01 00:00 file.txt\n',
                            'error': '',
                            'status': 0
                        },
                        ...
                    ]
                }

    
        异步执行入口。三种行为按顺序串行执行：
        1. requirements：先安装依赖（写 requirements.txt 到沙盒，pip install -r）；
        2. python_code：然后执行 Python 代码列表（每段独立调用 python_executor）；
        3. shell_command：最后执行 shell 命令。

        关键设计：
        - 用 async with SandboxFactory.create_sandbox：自动管理沙盒生命周期，退出时清理；
        - requirements 用 uuid 子目录隔离：避免多沙盒并发时文件冲突；
        - 单字符串 vs 列表：调用方可传单条或多条，内部统一为列表处理。
        """
        from ms_enclave.sandbox import SandboxFactory
        from ms_enclave.sandbox.model import SandboxType

        results: Dict[str, Any] = {
            'python_executor': [],
            'shell_executor': [],
        }

        async with SandboxFactory.create_sandbox(
                SandboxType.DOCKER, self.sandbox_config) as sandbox:

            if requirements:
                # 中文学习注释：用 uuid 隔离避免并发冲突。requirements 写入沙盒后 pip 安装。
                requirements_file = f'/{str(uuid.uuid4())}/requirements.txt'
                await sandbox.execute_tool(
                    'file_operation', {
                        'operation': 'write',
                        'file_path': f'{requirements_file}',
                        'content': '\n'.join(requirements)
                    })

                result_requirements = await sandbox.execute_command(
                    f'pip install -r {requirements_file}')
                logger.info(result_requirements.stdout)

            if python_code:
                # 单字符串规范化为列表：让后续循环逻辑统一
                if isinstance(python_code, str):
                    python_code = [python_code]

                for py_item in python_code:
                    py_result = await sandbox.execute_tool(
                        'python_executor', {'code': py_item})

                    results['python_executor'].append({
                        'output':
                        py_result.output,
                        'error':
                        py_result.error,
                        'status':
                        py_result.status
                    })

            if shell_command:
                if isinstance(shell_command, str):
                    shell_command = [shell_command]

                for shell_item in shell_command:
                    shell_result = await sandbox.execute_command(shell_item)

                    results['shell_executor'].append({
                        'output':
                        shell_result.stdout,
                        'error':
                        shell_result.stderr,
                        'status':
                        shell_result.status
                    })

        return results

    def execute(self,
                python_code: Union[str, List[str]] = None,
                shell_command: Union[str, List[str]] = None,
                requirements: List[str] = None) -> Dict[str, Any]:
        """
        Synchronously execute Python code and shell commands within the sandbox.

        Args:
            python_code (Union[str, List[str]]): Python code snippet(s) to execute.
                e.g. "print('Hello World')", or ["print('Hello World')", "x = 5; print(x)"]
            shell_command (Union[str, List[str]]): Shell command(s) to execute.
                e.g. "ls -al /data", or ["ls -al /data", "echo 'Hello World'"]
            requirements (List[str]): List of Python packages to install before execution.

        Returns:
            Dict[str, Any]: A dictionary containing the results of the executions.

    
        同步包装：用 asyncio.run 跑 async_execute。

        为什么不直接写同步实现：
        - ms-enclave SDK 是异步的，sync 实现需要重新写一遍且更复杂；
        - asyncio.run 启动新事件循环跑 coroutine，是 sync→async 桥接的标准做法；
        - 注意：本方法不能在已有事件循环内调用（会报 RuntimeError），那种场景用 async_execute。
        """
        import asyncio

        return asyncio.run(
            self.async_execute(
                python_code=python_code,
                shell_command=shell_command,
                requirements=requirements))
