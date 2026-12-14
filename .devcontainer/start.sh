#!/usr/bin/env bash
# Запуск DocsAnalyzer в GitHub Codespaces.
# Без аргументов скрипт идемпотентен: повторный старт не поднимает второй uvicorn.
# С аргументом --restart или RESTART=1 перезапускает сервер (например, после
# git pull с изменёнными шаблонами).
set -euo pipefail

cd "$(dirname "$0")/.."

PORT="${PORT:-8000}"
HEALTH_URL="http://127.0.0.1:${PORT}/healthz"
PID_FILE=".devcontainer/uvicorn.pid"
RESTART="${RESTART:-0}"
if [[ "${1:-}" == "--restart" ]]; then
  RESTART=1
fi

if [[ -z "${YANDEX_API_KEY:-}" && ! -f .env ]]; then
  echo "Внимание: нет YANDEX_API_KEY и .env — интерфейс откроется, анализ не заработает."
  echo "Добавьте секреты Codespaces или создайте .env из .env.example."
fi

if [[ "$RESTART" == "1" && -f "$PID_FILE" ]]; then
  old_pid="$(cat "$PID_FILE" || true)"
  if [[ -n "$old_pid" ]] && kill -0 "$old_pid" 2>/dev/null; then
    echo "Останавливаю прежний процесс ${old_pid}"
    kill "$old_pid" 2>/dev/null || true
    for _ in $(seq 1 10); do
      kill -0 "$old_pid" 2>/dev/null || break
      sleep 1
    done
  fi
  rm -f "$PID_FILE"
fi

if curl -fsS "$HEALTH_URL" >/dev/null 2>&1; then
  echo "DocsAnalyzer уже запущен на порту ${PORT}"
  echo "Перезапуск после изменений кода: bash .devcontainer/start.sh --restart"
  exit 0
fi

mkdir -p logs
nohup python -m uvicorn app.web.server:app \
  --host 0.0.0.0 --port "${PORT}" \
  --proxy-headers --forwarded-allow-ips="*" \
  > logs/uvicorn.log 2>&1 &
echo $! > "$PID_FILE"

for _ in $(seq 1 20); do
  if curl -fsS "$HEALTH_URL" >/dev/null 2>&1; then
    echo "DocsAnalyzer запущен: http://127.0.0.1:${PORT}"
    exit 0
  fi
  sleep 1
done

echo "Сервер не ответил за 20 с, смотрите logs/uvicorn.log"
exit 1
