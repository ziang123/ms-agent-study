"""
本模块定义深度研究流程中的数据模型与进度展示工具。

为什么独立成模块：
- 把"研究状态、请求/响应契约、UI 进度展示"这些跨 workflow 共用的数据结构集中管理；
- 用 pydantic BaseModel 强制契约一致性，避免 dict 字段拼写错误；
- ProgressTracker 用 rich 渲染 spinner，让长耗时研究有可视化反馈。

架构意义：
- 研究工作流（ResearchWorkflow）会按"depth × breadth"二维展开搜索；
- 这些模型让深度/广度/查询数等维度成为强类型字段，便于打日志、序列化、UI 显示；
- ResearchRequest/Response 同时也是对外 API 契约（FastAPI 等可直接复用）。
"""
from typing import Dict, List, Optional

from pydantic import BaseModel, Field
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

# 全局 Console：rich 渲染需要 console 实例，模块级单例避免重复构造
console = Console()


class ResearchProgress(BaseModel):
    """Model for tracking research progress.


    研究进度的瞬时快照模型，研究流程每完成一次操作都会构造一个新实例并交给 ProgressTracker 显示。

    字段含义：
    - current_depth/total_depth：深度递归层级（每深一层 = 在已得 learnings 基础上继续追问）；
    - current_breadth/total_breadth：广度（同一层级要触发的并行搜索数）；
    - current_query：当前正在执行的搜索词（用于 UI 展示前 50 字）；
    - total_queries/completed_queries：总查询数/已完成数，便于估算剩余时间。
    """

    current_depth: int
    total_depth: int
    current_breadth: int
    total_breadth: int
    current_query: Optional[str] = None
    total_queries: int
    completed_queries: int


class ResearchResult(BaseModel):
    """Model for research results.


    研究最终累积的结果容器，跨整个研究流程持续累加。

    字段含义：
    - learnings：所有搜索得出的"知识点"汇总，去重后用于最终报告；
    - visited_urls：所有访问过的 URL，用作引用列表；
    - resource_map：可选的资源映射（如 URL → 摘要 / 截图路径），供报告渲染时使用。

    设计取舍：
    用 default_factory=list/dict 而非默认值 [] 是 pydantic 推荐做法，避免可变默认值的共享坑。
    """

    learnings: List[str] = Field(default_factory=list)
    visited_urls: List[str] = Field(default_factory=list)
    resource_map: Dict[str, str] = Field(default_factory=dict)


class ResearchRequest(BaseModel):
    """Request model for research API.


    对外暴露研究服务时的请求契约（HTTP API、CLI 等都可复用）。

    字段约束：
    - depth ∈ [1, 5]：限制递归深度，避免无限发散导致 LLM token 爆炸；
    - breadth ∈ [1, 10]：限制每层广度，控制单次研究的总查询数 ≤ depth × breadth。
    """

    query: str = Field(..., description='Research query')
    depth: int = Field(default=2, ge=1, le=5, description='Research depth')
    breadth: int = Field(
        default=4, ge=1, le=10, description='Research breadth')


class ResearchResponse(BaseModel):
    """Response model for research API.


    研究服务的响应契约：除了最终 answer，还把 learnings 和 visited_urls 暴露给客户端，
    便于前端展示"研究路径"或做后续的二次分析。
    """

    success: bool
    answer: str
    learnings: List[str]
    visited_urls: List[str]


class LearningsResponse(BaseModel):
    """Response model for processed search results.


    LLM 解析单次搜索结果的产物：把搜索结果转成"提炼知识点 + 后续追问"二元组，
    驱动深度研究的递归循环：本轮 learnings 沉淀 + 本轮 follow_up_questions 触发下一层搜索。

    字段含义：
    - learnings：从搜索结果中归纳的事实/观点；
    - follow_up_questions：值得继续深挖的问题，下一轮递归的输入。
    """

    learnings: List[str] = Field(
        ..., description='List of learnings extracted from search results')
    follow_up_questions: List[str] = Field(
        ..., description='List of follow-up questions for further research')


class ProgressTracker:
    """Track and display research progress.


    研究流程的可视化进度跟踪器，封装 rich.Progress 的 spinner 渲染。

    设计要点：
    - 实现 __enter__/__exit__ 支持 with 语句，避免遗忘清理；
    - 内部包装 rich.Progress 而非继承，简化接口（外层只关心 update_progress）；
    - update_progress 只刷新文本，spinner 持续转动，UI 友好。

    使用示例：
        with ProgressTracker() as tracker:
            tracker.update_progress(ResearchProgress(...))
    """

    def __init__(self):
        # 延迟初始化：实际 Progress 在 __enter__ 中创建，避免构造时占用资源
        self.progress: Optional[Progress] = None
        self.task_id: Optional[int] = None

    def __enter__(self):
        # 创建 rich Progress：SpinnerColumn 转圈 + TextColumn 显示描述
        self.progress = Progress(
            SpinnerColumn(),
            TextColumn('[progress.description]{task.description}'),
            console=console)
        self.progress.__enter__()
        # total=None 表示"不确定总量"，spinner 一直转直到 __exit__
        self.task_id = self.progress.add_task(
            'Starting research...', total=None)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # 委托给内部 progress 的 __exit__，保证 spinner 正确关闭
        if self.progress:
            self.progress.__exit__(exc_type, exc_val, exc_tb)

    def update_progress(self, research_progress: ResearchProgress) -> None:
        """Update the progress display.

    
        刷新进度条文本：把 ResearchProgress 字段拼成单行字符串展示。
        当前查询截断到前 50 字，避免长查询撑破终端宽度。
        """
        if self.progress and self.task_id is not None:
            description = (
                f'Depth: {research_progress.current_depth}/{research_progress.total_depth}, '
                f'Breadth: {research_progress.current_breadth}/{research_progress.total_breadth}, '
                f'Queries: {research_progress.completed_queries}/{research_progress.total_queries}'
            )
            if research_progress.current_query:
                # 查询过长会污染 UI，截前 50 字符并加省略号
                description += f' - {research_progress.current_query[:50]}...'

            self.progress.update(self.task_id, description=description)
