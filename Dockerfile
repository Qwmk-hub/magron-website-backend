FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# 의존성을 소스보다 먼저 복사해 레이어 캐시를 살린다.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py .
COPY app ./app

RUN useradd --create-home --uid 1000 appuser
USER appuser

EXPOSE 8000

# Railway는 PORT를 주입한다. 컴포즈/로컬에서는 8000으로 떨어진다.
# exec로 uvicorn을 PID 1로 만들어야 SIGTERM이 전달되고 lifespan 종료(redis aclose)가 돈다.
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]
