# Redis 비동기 클라이언트 싱글턴
import redis.asyncio as redis

from app.config import settings

# decode_responses=True 로 문자열/정수 응답을 파이썬 str 로 자동 디코딩한다.
redis_client: redis.Redis = redis.from_url(
    settings.redis_url,
    encoding="utf-8",
    decode_responses=True,
)
