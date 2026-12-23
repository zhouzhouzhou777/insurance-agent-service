class ApplicationError(Exception):
    """应用业务异常基类"""

    status_code: int = 500  # 默认状态码
    code: str = "APPLICATION_ERROR"  # 默认异常code
    message: str = "服务器内部错误"  # 默认异常提示


class RateLimitExceededError(ApplicationError):
    """触发限流异常"""

    status_code: int = 429
    code: str = "RATE_LIMIT_EXCEEDED"
    message: str = "请求过于频繁，请稍后再试"
