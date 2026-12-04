# Источники корпуса RAG

Корпус собран из открытых текстов, опубликованных на legalacts.ru (ЮИС Легалакт) и zakonrf.info. Это агрегаторы, а не официальные публикаторы: перед юридическим использованием сверяйте редакцию с официальным источником. Для каждой статьи указана ссылка на документ в оглавлении; конкретные статьи сохранены в `docs/*.md`.

Дата сборки: 2026-12-04.

| Файл | Документ | Статей | Символов | Оценка страниц | Источник |
|---|---|---:|---:|---:|---|
| `135-fz-konkurenciya.md` | Федеральный закон от 26.07.2006 N 135-ФЗ «О защите конкуренции» | 3 | 34264 | ~19 | [открыть](https://legalacts.ru/doc/FZ-o-zawite-konkurencii/) |
| `14-fz-ooo.md` | Федеральный закон от 08.02.1998 N 14-ФЗ «Об обществах с ограниченной ответственностью» | 23 | 94876 | ~53 | [открыть](https://legalacts.ru/doc/14_FZ-ob-obwestvah-s-ogranichennoj-otvetstvennostju/) |
| `152-fz-pd.md` | Федеральный закон от 27.07.2006 N 152-ФЗ «О персональных данных» | 14 | 65103 | ~36 | [открыть](https://legalacts.ru/doc/152_FZ-o-personalnyh-dannyh/) |
| `223-fz-zakupki.md` | Федеральный закон от 18.07.2011 N 223-ФЗ «О закупках товаров, работ, услуг» | 8 | 91063 | ~51 | [открыть](https://legalacts.ru/doc/223_FZ-o-zakupkah-tovarov_-rabot_-uslug-otdelnymi-vidami-juridicheskih-lic/) |
| `38-fz-reklama.md` | Федеральный закон от 13.03.2006 N 38-ФЗ «О рекламе» | 11 | 69716 | ~39 | [открыть](https://legalacts.ru/doc/federalnyi-zakon-ot-13032006-n-38-fz-o/) |
| `402-fz-buhuchet.md` | Федеральный закон от 06.12.2011 N 402-ФЗ «О бухгалтерском учёте» | 17 | 50674 | ~28 | [открыть](https://legalacts.ru/doc/402_FZ-o-buhgalterskom-uchete/) |
| `44-fz-zakupki.md` | Федеральный закон от 05.04.2013 N 44-ФЗ «О контрактной системе» | 32 | 348818 | ~194 | [открыть](https://legalacts.ru/doc/44_FZ-o-kontraktnoj-sisteme/) |
| `gk-rf-1.md` | Гражданский кодекс РФ. Часть первая | 50 | 54521 | ~30 | [открыть](https://legalacts.ru/kodeks/GK-RF-chast-1/) |
| `gk-rf-2-podryad-uslugi.md` | Гражданский кодекс РФ. Часть вторая. Подряд и услуги | 33 | 26531 | ~15 | [открыть](https://legalacts.ru/kodeks/GK-RF-chast-2/) |
| `gk-rf-2-postavka.md` | Гражданский кодекс РФ. Часть вторая. Поставка | 19 | 16699 | ~9 | [открыть](https://legalacts.ru/kodeks/GK-RF-chast-2/) |
| `nk-rf-1.md` | Налоговый кодекс РФ. Часть первая | 5 | 26947 | ~15 | [открыть](https://legalacts.ru/kodeks/NK-RF-chast-1/) |
| `nk-rf-2.md` | Налоговый кодекс РФ. Часть вторая. НДС и налог на прибыль | 12 | 253606 | ~141 | [открыть](https://www.zakonrf.info/nk/146/) |
| `zpp.md` | Закон РФ от 07.02.1992 N 2300-1 «О защите прав потребителей» | 28 | 89038 | ~49 | [открыть](https://legalacts.ru/doc/ZZPP/) |

## Как обновить корпус

```bash
python -m scripts.import_norm --all --refresh
python -m scripts.validate_corpus
```

Исходные HTML-страницы кэшируются в `.cache/legalacts/` (в git не попадает). При повторном запуске без `--refresh` скачивание не выполняется.
