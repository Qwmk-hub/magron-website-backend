# 애플리케이션 예외 정의 및 FastAPI 예외 핸들러 등록
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


class AppError(Exception):
    """서비스 전역에서 사용하는 예외의 베이스 클래스.

    status_code / code / message 를 서브클래스에서 재정의하고,
    등록된 핸들러가 이를 일관된 JSON 형태로 응답한다.
    """

    status_code: int = 500
    code: str = "internal_error"
    message: str = "서버 오류가 발생했습니다."

    def __init__(self, message: str | None = None, *, retry_after: int | None = None) -> None:
        # retry_after(초)는 429 등에서 클라이언트에 재시도 시점을 알려줄 때 사용한다.
        self.message = message or self.message
        self.retry_after = retry_after
        super().__init__(self.message)


class TooManyRequestsError(AppError):
    """레이트 리밋 계열의 베이스 예외 (HTTP 429)."""

    status_code = 429
    code = "rate_limit_exceeded"
    message = "요청이 너무 많습니다. 잠시 후 다시 시도해 주세요."


class MinuteLimitError(TooManyRequestsError):
    """IP당 1분 요청 횟수 초과."""

    code = "minute_limit_exceeded"
    message = "짧은 시간에 너무 많이 요청했습니다. 잠시 후 다시 시도해 주세요."


class DailyLimitError(TooManyRequestsError):
    """IP당 하루 요청 횟수 초과."""

    code = "daily_limit_exceeded"
    message = "하루 사용 가능 횟수를 모두 사용했습니다. 내일 다시 시도해 주세요."


class ConcurrentRequestError(TooManyRequestsError):
    """IP당 동시 요청 1개 제한 위반 (이전 요청이 아직 처리 중)."""

    code = "concurrent_request"
    message = "이전 요청을 처리하고 있습니다. 응답을 받은 뒤 다시 시도해 주세요."


async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
    headers: dict[str, str] = {}
    if exc.retry_after is not None:
        headers["Retry-After"] = str(exc.retry_after)

    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": exc.code, "message": exc.message}},
        headers=headers,
    )


def register_error_handlers(app: FastAPI) -> None:
    """앱에 예외 핸들러를 등록한다. main.py 에서 호출."""
    app.add_exception_handler(AppError, app_error_handler)
