# IP 기반 레이트 리밋: 동시 요청 1개 / 1분 N회 / 하루 N회
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

import redis.asyncio as redis
from fastapi import Request

from app.config import settings
from app.core.error import (
    ConcurrentRequestError,
    DailyLimitError,
    MinuteLimitError,
)
from app.core.redis_client import redis_client

# 하루 경계는 한국 시간(KST) 자정 기준으로 리셋한다.
KST = timezone(timedelta(hours=9))


def get_client_ip(request: Request) -> str:
    """리버스 프록시 뒤에서도 실제 클라이언트 IP를 추출한다.

    nginx 등 프록시가 설정한 X-Forwarded-For(첫 번째 항목이 원 클라이언트) →
    X-Real-IP → 직접 연결 IP 순으로 확인한다.
    """
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()

    real_ip = request.headers.get("x-real-ip")
    if real_ip:
        return real_ip.strip()

    if request.client:
        return request.client.host

    return "unknown"


def _seconds_until_midnight_kst() -> int:
    now = datetime.now(KST)
    tomorrow = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return max(1, int((tomorrow - now).total_seconds()))


class RateLimiter:
    def __init__(
        self,
        client: redis.Redis,
        *,
        per_minute: int,
        per_day: int,
        lock_ttl: int,
    ) -> None:
        self.client = client
        self.per_minute = per_minute
        self.per_day = per_day
        self.lock_ttl = lock_ttl

    @asynccontextmanager
    async def guard(self, ip: str):
        """IP에 대한 레이트 리밋을 적용하는 async 컨텍스트 매니저.

        1) 동시 요청 락 획득 (실패 시 즉시 429)
        2) 1분 카운터 검사
        3) 하루 카운터 검사
        모든 검사를 통과하면 with 블록 본문(=LLM 호출)이 실행되고,
        블록을 벗어날 때 동시 요청 락이 해제된다.
        """
        lock_key = f"rl:lock:{ip}"

        # 동시 요청 제한: SET NX 로 락을 잡는다. 이미 있으면 처리 중인 요청이 있는 것.
        # lock_ttl 은 요청이 비정상 종료돼도 락이 영구히 남지 않도록 하는 안전장치.
        acquired = await self.client.set(lock_key, "1", nx=True, ex=self.lock_ttl)
        if not acquired:
            raise ConcurrentRequestError(retry_after=self.lock_ttl)

        try:
            await self._check_minute(ip)
            await self._check_day(ip)
            yield
        finally:
            await self.client.delete(lock_key)

    async def _check_minute(self, ip: str) -> None:
        # 고정 윈도우: INCR 후 키가 TTL 없으면 60초를 건다.
        key = f"rl:min:{ip}"
        async with self.client.pipeline(transaction=True) as pipe:
            pipe.incr(key)
            pipe.ttl(key)
            count, ttl = await pipe.execute()
        if ttl < 0:
            await self.client.expire(key, 60)
        if count > self.per_minute:
            raise MinuteLimitError(retry_after=60)

    async def _check_day(self, ip: str) -> None:
        # 날짜를 키에 포함해 KST 자정에 자연 리셋, TTL로 키를 정리한다.
        today = datetime.now(KST).strftime("%Y%m%d")
        key = f"rl:day:{ip}:{today}"
        async with self.client.pipeline(transaction=True) as pipe:
            pipe.incr(key)
            pipe.ttl(key)
            count, ttl = await pipe.execute()
        if ttl < 0:
            await self.client.expire(key, _seconds_until_midnight_kst())
        if count > self.per_day:
            raise DailyLimitError(retry_after=_seconds_until_midnight_kst())


rate_limiter = RateLimiter(
    redis_client,
    per_minute=settings.rate_limit_per_minute,
    per_day=settings.rate_limit_per_day,
    lock_ttl=settings.rate_limit_lock_ttl,
)


async def rate_limit_guard(request: Request):
    """FastAPI 의존성. 챗봇 엔드포인트에 붙여 레이트 리밋을 강제한다."""
    ip = get_client_ip(request)
    async with rate_limiter.guard(ip):
        yield
