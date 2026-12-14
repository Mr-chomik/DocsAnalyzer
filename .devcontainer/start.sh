#!/usr/bin/env bash
# Запуск DocsAnalyzer в GitHub Codespaces.
# Скрипт идемпотентен: повторный старт не поднимает второй uvicorn.
set -euo pipefail

cd "$(dirname "$0")/.."

PORT="${PORT:-8000}"
HEALTH_URL="http://127.0.0.1:${PORT}/healthz"

if [[ -z "${YANDEX_API_KEY:-}" && ! -f .env ]]; then
  echo "Внимание: нет YANDEX_API_KEY и .env — интерфейс откроется, анализ не заработает."
  echo "Добавьте секреты Codespaces или создайте .env из .env.example."
fi

if curl -fsS "$HEALTH_URL" >/dev/null 2>&1; then
  echo "DocsAnalyzer уже запущен на порту ${PORT}"
  exit 0
fi

mkdir -p logs
nohup python -m uvicorn app.web.server:app \
  --host 0.0.0.0 --port "${PORT}" \
  > logs/uvicorn.log 2>&1 &
echo $! > .devcontainer/uvicorn.pid

for _ in $(seq 1 20); do
  if curl -fsS "$HEALTH_URL" >/dev/null 2>&1; then
    echo "DocsAnalyzer запущен: http://127.0.0.1:${PORT}"
    exit 0
  fi
  sleep 1
done

echo "Сервер не ответил за 20 с, смотрите logs/uvicorn.log"
exit 1
