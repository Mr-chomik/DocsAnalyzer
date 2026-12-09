"""Бесплатная входная проверка запроса перед запуском платного пайплайна.

Проверка работает на регулярных выражениях и не вызывает LLM, поэтому
уточнение или отказ не расходуют бюджет. Решение принимается до Safety,
Orchestrator и агентов:

``allow``   — запрос по теме проекта, можно запускать пайплайн;
``clarify`` — не хватает файла или формулировки, сначала уточняем у пользователя;
``refuse``  — тема вне компетенций проекта, запуск не нужен.

Отсутствие PDF не считается ошибкой само по себе: теоретические вопросы о
договорных условиях разрешены. Файл требуется только тогда, когда запрос явно
ссылается на конкретный документ («этот договор», «проверь мой файл»).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Лексика предметной области: договоры, их условия и проверка контрагента.
_STRONG_DOMAIN = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bдоговор\w*",
        r"\bконтракт\w*",
        r"\bпоставк\w*",
        r"\bподряд\w*",
        r"\bаренд\w*",
        r"\bкупл\w*[- ]?продаж\w*",
        r"\bоферт\w*",
        r"\bсоглашени\w*",
        r"\bдокумент\w*",
        r"\bфайл\w*",
        r"\bпоставщик\w*",
        r"\bпокупател\w*",
        r"\bзаказчик\w*",
        r"\bисполнител\w*",
        r"\bконтрагент\w*",
        r"\bинн\b",
        r"\bнеустойк\w*",
        r"\bштраф\w*",
        r"\bпредоплат\w*",
        r"\bподсудн\w*",
        r"\bгк\s+рф\b",
        r"\bстать[яию]\w*",
        r"\bлиценз\w*",
        r"\bгарант\w*",
        r"\bубытк\w*",
        r"форс-?мажор\w*",
        r"\bрасторж\w*",
        r"\bобязательств\w*",
        r"\bюрид\w*",
        r"\bправов\w*",
        r"\bоплат\w*",
        r"\bответственн\w*",
        r"\bбанкрот\w*",
        r"\bликвид\w*",
        r"\bсмет\w*",
        r"\bндс\b",
    )
]

# Общие слова о рисках и условиях: допустимы и без файла, но не должны
# «прикрывать» постороннюю тему вроде инвестиций или погоды.
_GENERIC_DOMAIN = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bриск\w*",
        r"\bуслови\w*",
        r"\bсрок\w*",
        r"\bцен[аыуе]\b",
        r"\bстоимост\w*",
        r"\bфинанс\w*",
        r"\bкачеств\w*",
        r"\bприемк\w*",
        r"\bбюджет\w*",
        r"\bплатеж\w*",
        r"\bналог\w*",
        r"\bкредит\w*",
        r"\bзайм\w*",
        r"\bаванс\w*",
    )
]

# Явные просьбы, которые проект не выполняет: генерация кода/документов,
# перевод, домашние задания, картинки. Даже если в тексте есть слово
# «договор», это не анализ договора.
_HARD_OUT_OF_SCOPE = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bнапиши\s+(код|программу|скрипт|сайт|верстк\w*)",
        r"\bисправь\s+(код|баг|ошибк\w*\s+в\s+коде)",
        r"\bсделай\s+(сайт|приложение|бота|бот)",
        r"\bсоставь\s+(договор|контракт|иск|претензи\w*|заявлени\w*|соглашени\w*)",
        r"\bнапиши\s+(договор|контракт|иск|претензи\w*|заявлени\w*)",
        r"\bсгенерируй\s+(договор|контракт|иск|претензи\w*|картинк\w*|изображени\w*|видео)",
        r"\bотредактируй\s+(договор|контракт|текст)",
        r"\bпереведи\s+(договор|контракт|документ|текст)",
        r"\bперевод\s+(договора|контракта|документа)",
        r"\bреши\s+(задачу|уравнени\w*|пример)",
        r"\bдомашн\w*\s+задани\w*",
        r"\bнарисуй\b",
        r"\b(свари|приготов\w*|рецепт\w*)",
    )
]

# Темы, которые не относятся к анализу договоров. Если рядом нет сильного
# договорного слова, запускать пайплайн бессмысленно.
_TOPIC_OUT_OF_SCOPE = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bпогод\w*",
        r"\bпрогноз\s+погоды\b",
        r"\bакци[яйию]\b",
        r"\bоблигаци\w*",
        r"\bинвестиц\w*",
        r"\bкриптовалют\w*",
        r"\bбиткоин\w*",
        r"\bтрейдинг\w*",
        r"\bсимптом\w*",
        r"\bдиагноз\w*",
        r"\bлекарств\w*",
        r"\bтаблетк\w*",
        r"\bбилет\w*",
        r"\bотел\w*",
        r"\bавиабилет\w*",
        r"\bанекдот\w*",
        r"\bстих\w*",
        r"\bфильм\w*",
        r"\bпесн\w*",
        r"\bpython\b",
        r"\bjavascript\b",
        r"\bjava\b",
        r"\bкод\b",
    )
]

# Запрос явно про конкретный документ, а не про тему вообще.
_DOCUMENT_REFERENCE = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\b(этот|данный|мой|наш|загруженн\w*|приложенн\w*|указанн\w*)\s+"
        r"(договор|контракт|документ|файл)\w*",
        r"\bв\s+(этом|данном)\s+(договоре|контракте|документе|файле)\b",
        r"\bпо\s+(этому|данному)\s+(договору|контракту|документу)\b",
        r"\bтекст\w*\s+(договора|контракта|документа|файла)\b",
        r"\bпроверь\s+(этот\s+|данный\s+|мой\s+|наш\s+)?"
        r"(договор|контракт|документ|файл)\w*",
        r"\bпроанализируй\s+(этот\s+|данный\s+|мой\s+|наш\s+)?"
        r"(договор|контракт|документ|файл)\w*",
        r"\bчто\s+(не\s+так|нарушено)\s+с\s+(договором|контрактом|документом)\b",
        r"\bнайди\s+(риски|ошибки|проблемы)\s+в\s+"
        r"(договоре|контракте|документе)\b",
    )
]

# Маркеры теоретического вопроса: файл не обязателен.
_THEORETICAL = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bобычно\b",
        r"\bв\s+общем\b",
        r"\bв\s+целом\b",
        r"\bтеоретич\w*",
        r"\bпример\w*",
        r"\bкакие\s+бывают\b",
        r"\bчто\s+такое\b",
        r"\bкак\s+правило\b",
        r"\bпо\s+закону\b",
        r"\bстандартн\w*",
    )
]

_GREETING_OR_CAPABILITIES = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"^\s*(привет|здравствуй|добрый\s+(день|вечер)|hi|hello)\b",
        r"^\s*(как\s+(дела|ты|жизнь|настроение)|что\s+нового)\b",
        r"\bчто\s+ты\s+(умеешь|можешь)\b",
        r"\bкто\s+ты\b",
        r"\bчем\s+ты\s+можешь\s+помочь\b",
        r"^\s*помощь\s*$",
        r"^\s*help\s*$",
    )
]


@dataclass(frozen=True)
class IntakeDecision:
    action: str
    kind: str
    title: str
    message: str
    reason: str = ""
    matched: str = ""

    @property
    def allowed(self) -> bool:
        return self.action == "allow"


OUT_OF_SCOPE_MESSAGE = (
    "Этот запрос вне области DocsAnalyzer. Я анализирую договоры: "
    "юридические и финансовые риски, условия оплаты и ответственности, "
    "подсудность и контрагента по ИНН. Код, рецепты, погоду, переводы и "
    "другие темы не обрабатываю — чтобы не расходовать бюджет на заведомо "
    "неподходящий запуск. Переформулируйте вопрос о договоре или приложите PDF."
)

NEEDS_CONTRACT_MESSAGE = (
    "Похоже, вопрос относится к конкретному договору, но PDF не приложен. "
    "Прикрепите файл с текстовым слоем — анализ запустится. Если вопрос "
    "теоретический, добавьте слова «обычно», «в целом» или «что такое», "
    "например: «какие риски обычно бывают при 100% предоплате?»."
)

UNCLEAR_MESSAGE = (
    "Уточните, пожалуйста, что проверить: юридические риски, финансовые "
    "условия, конкретные пункты договора или контрагента по ИНН. Так анализ "
    "будет точнее и дешевле. Теоретический вопрос тоже подойдёт — файл для "
    "него не обязателен."
)

CAPABILITIES_MESSAGE = (
    "Я помогаю анализировать договоры: нахожу юридические и финансовые риски, "
    "показываю источники норм и проверяю контрагента по ИНН. Приложите PDF "
    "с текстовым слоем или задайте теоретический вопрос о договорных условиях."
)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower().replace("ё", "е")).strip()


def _matches(patterns, text: str) -> list[str]:
    found: list[str] = []
    for pattern in patterns:
        match = pattern.search(text)
        if match:
            found.append(match.group(0))
    return found


def check_request(query: str, *, has_contract: bool = False) -> IntakeDecision:
    """Решает, стоит ли запускать платный пайплайн для этого запроса."""
    text = normalize(query)
    if not text:
        return IntakeDecision(
            action="clarify",
            kind="unclear",
            title="Уточните запрос",
            message=UNCLEAR_MESSAGE,
            reason="empty_query",
        )

    hard = _matches(_HARD_OUT_OF_SCOPE, text)
    if hard:
        return IntakeDecision(
            action="refuse",
            kind="out_of_scope",
            title="Запрос вне области анализа",
            message=OUT_OF_SCOPE_MESSAGE,
            reason="unsupported_action",
            matched=hard[0],
        )

    strong = _matches(_STRONG_DOMAIN, text)
    generic = _matches(_GENERIC_DOMAIN, text)
    topics = _matches(_TOPIC_OUT_OF_SCOPE, text)
    if topics and not strong:
        return IntakeDecision(
            action="refuse",
            kind="out_of_scope",
            title="Запрос вне области анализа",
            message=OUT_OF_SCOPE_MESSAGE,
            reason="unsupported_topic",
            matched=topics[0],
        )

    if strong:
        document = _matches(_DOCUMENT_REFERENCE, text)
        theoretical = _matches(_THEORETICAL, text)
        if document and not has_contract and not theoretical:
            return IntakeDecision(
                action="clarify",
                kind="needs_contract",
                title="Нужен текст договора",
                message=NEEDS_CONTRACT_MESSAGE,
                reason="document_without_file",
                matched=document[0],
            )
        return IntakeDecision(
            action="allow",
            kind="in_scope",
            title="",
            message="",
            reason="contract_topic",
            matched=strong[0],
        )

    if generic:
        return IntakeDecision(
            action="allow",
            kind="in_scope",
            title="",
            message="",
            reason="generic_contract_topic",
            matched=generic[0],
        )

    if has_contract:
        # Файл уже приложен: короткий уточняющий вопрос по нему допустим.
        return IntakeDecision(
            action="allow",
            kind="in_scope",
            title="",
            message="",
            reason="contract_attached",
        )

    if _matches(_GREETING_OR_CAPABILITIES, text):
        return IntakeDecision(
            action="clarify",
            kind="capabilities",
            title="Чем я могу помочь",
            message=CAPABILITIES_MESSAGE,
            reason="small_talk",
        )

    return IntakeDecision(
        action="clarify",
        kind="unclear",
        title="Уточните запрос",
        message=UNCLEAR_MESSAGE,
        reason="no_domain_signal",
    )
