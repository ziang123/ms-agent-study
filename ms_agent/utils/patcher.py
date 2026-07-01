"""
中文学习注释（模块概览）：
本模块提供"临时打补丁"装饰器，让函数执行期间替换某对象的属性，结束后自动还原。

为什么独立成模块：
- 测试场景常需要临时 mock 某个全局函数 / 模块属性（如 monkey-patch）；
- unittest.mock.patch 也能做，但语法更繁琐；本模块提供函数式装饰器风格更轻量；
- 把通用的"打补丁 + 还原"封装成 patch() 函数，避免到处写 try/finally。

架构意义：
- 是测试工具的基础设施，业务代码不应使用（生产代码应该依赖注入而非打补丁）；
- 与 functools.wraps 配合保持装饰函数元信息（__name__/__doc__）。
"""
import functools
from typing import Any, Callable, TypeVar

T = TypeVar('T')


def patch(target_object: Any, attribute_name: str,
          patch_value: Any) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """
    A decorator factory that patches an attribute of an object for the duration
    of a function's execution.

    Args:
        target_object (Any): The object (e.g., class instance, module) to patch.
        attribute_name (str): The name of the attribute or method to replace.
        patch_value (Any): The new value or function to use as the patch.

    Returns:
        A decorator that can be applied to a function.

    中文学习注释：
    装饰器工厂模式：先调 patch(...) 拿到装饰器，再用它装饰目标函数。

    使用示例：
        @patch(some_module, 'some_function', mock_function)
        def test_xxx():
            # 在这里 some_module.some_function 已被 mock 替换
            ...
        # 调用结束后 some_module.some_function 自动还原

    设计要点：
    - try/finally 保证还原：即使被装饰函数抛异常也会恢复原值；
    - 在调用时检查属性存在：避免拼写错误时静默失败；
    - functools.wraps 保留原函数元数据：让装饰后的函数仍能被 IDE 识别。
    """

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        """This is the actual decorator. It takes a function and returns a wrapped version of it.

        中文学习注释：第二层闭包：接受被装饰函数，返回 wrapper。
        """

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            """
            This is the wrapper function. It executes extra logic before and after
            calling the original function.

            中文学习注释：第三层闭包：实际调用时执行的包装逻辑。
            """
            # Check if the target attribute exists
            # 中文学习注释：早检查避免拼写错误导致 setattr 静默成功
            if not hasattr(target_object, attribute_name):
                raise AttributeError(
                    f'{target_object} does not have attribute {attribute_name}'
                )

            # 1. Save the original value (similar to __enter__)
            # 保存原值：这是"还原"的关键基础
            original_value = getattr(target_object, attribute_name)

            # Use a try...finally block to ensure the patch is always reverted
            try:
                # 2. Apply the patch (similar to __enter__)
                # 应用补丁：在原对象上替换属性
                setattr(target_object, attribute_name, patch_value)

                # 3. Execute the original decorated function
                # 执行原函数：此时所有调用 target_object.attribute_name 的代码都看到 patch_value
                result = func(*args, **kwargs)
                return result
            finally:
                # 4. Restore the original value (similar to __exit__)
                # finally 保证还原：即使 func 抛异常也要恢复，避免污染全局状态
                setattr(target_object, attribute_name, original_value)

        return wrapper

    return decorator
