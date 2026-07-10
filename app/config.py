from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"

    cors_origins: str = "http://localhost:5173"

    # LLM 요약 시 컨텍스트로 넘길 문서 최대 개수.
    # 현재 문서 전체(약 35k 토큰)가 컨텍스트에 들어가므로 전부 넘긴다.
    # 코퍼스가 이 상한을 넘기면 키워드 상위 문서만 선택된다.
    max_context_docs: int = 12

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


settings = Settings()
