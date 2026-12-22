```mermaid
flowchart TD
    U[Браузер<br/>чат, диалоги, источники, память] -->|HTMX, /jobs/ID| W[FastAPI + Jinja2 + HTMX<br/>server.py, run_pipeline в фоне]
    W -->|run_pipeline| O[Orchestrator<br/>план, fast/strong, агрегация]
    O -->|план JSON| S[Safety<br/>4 точки скрининга]
    O -->|задачи| L[Legal<br/>RAG и цитаты]
    O -->|задачи| F[Financial<br/>MCP и контрагент]
    S & L & F -->|вызовы| Y[Yandex Foundation Models<br/>aliceai-llm-flash, yandexgpt-5.1]
    Y -->|ответы| S & L & F
    S & L & F -->|артефакты| A[workspace/*.md, memory/user.json, logs/events.jsonl, confirm-гейт]
```