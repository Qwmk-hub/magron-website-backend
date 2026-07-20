from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"

    # 운영 프론트엔드 오리진. 로컬 개발 시 CORS_ORIGINS 로 덮어쓴다.
    # GitHub Pages 는 오리진이 사용자 도메인까지다. 레포 경로(/magron-project-frontend/)는
    # Origin 헤더에 포함되지 않으므로 넣으면 안 된다.
    cors_origins: str = "https://qwmk-hub.github.io"

    # 레이트 리밋 (IP 기준). Docker Compose 서비스명 `redis` 기준.
    # 로컬에서 직접 띄울 때는 REDIS_URL=redis://localhost:6379/0 으로 덮어쓴다.
    redis_url: str = "redis://redis:6379/0"
    rate_limit_per_minute: int = 3  # IP당 1분 허용 요청 수
    rate_limit_per_day: int = 10  # IP당 하루 허용 요청 수
    rate_limit_lock_ttl: int = 30  # 동시 요청 락 TTL(초). 요청 비정상 종료 대비 안전장치.

    # LLM 요약 시 컨텍스트로 넘길 문서 최대 개수.
    # 현재 문서 전체(약 35k 토큰)가 컨텍스트에 들어가므로 전부 넘긴다.
    # 코퍼스가 이 상한을 넘기면 키워드 상위 문서만 선택된다.
    max_context_docs: int = 12

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


settings = Settings()
