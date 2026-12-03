"""Гибридная классификация тональности русских отзывов.

Словарь составлен вручную из частотных оценочных слов, встречающихся в
отзывах о товарах и услугах. Он сопоставляется с нормальными формами, а не
с произвольными началами слов; для модели также сохраняются исходные слова
и символьные признаки, поскольку морфологический разбор неоднозначен.
Правила учитывают отрицания и оценивают клаузу локально; повторы одного
слова внутри клаузы не наращивают её вес, а противоположные оценки могут
дать нейтральный результат.

Для обучения используется итоговая категория Whole, если она есть. Если
её нет, тональность отзыва определяется голосованием по аспектам Whole;
ничья и метка both считаются нейтральными, absence не обучается.
Обучающие XML охватывают автомобили и гостиницы, поэтому качество на других
темах ими не подтверждается.
"""

from collections import Counter
from functools import lru_cache
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import pymorphy3
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline


PROJECT_DIR = Path(__file__).resolve().parent
TRAIN_FILES = (
    PROJECT_DIR / "source" / "SentiRuEval_car_markup_train.xml",
    PROJECT_DIR / "source" / "SentiRuEval_rest_markup_train.xml",
)

LABEL_TO_RUSSIAN = {
    "positive": "положительный",
    "negative": "отрицательный",
    "neutral": "нейтральный",
}

# Ключи словаря — нормальные формы, значения: положительная/отрицательная оценка.
SENTIMENT_LEXICON = {
    "отличный": 1,
    "отлично": 1,
    "прекрасный": 1,
    "прекрасно": 1,
    "замечательный": 1,
    "замечательно": 1,
    "хороший": 1,
    "хорошо": 1,
    "неплохой": 1,
    "неплохо": 1,
    "лучший": 1,
    "нравиться": 1,
    "понравиться": 1,
    "любить": 1,
    "довольный": 1,
    "рад": 1,
    "удобный": 1,
    "уютный": 1,
    "вкусный": 1,
    "красивый": 1,
    "качественный": 1,
    "надежный": 1,
    "надёжный": 1,
    "быстрый": 1,
    "рекомендовать": 1,
    "спасибо": 1,
    "недорогой": 1,
    "недорого": 1,
    "плохой": -1,
    "ужасный": -1,
    "ужасно": -1,
    "отвратительный": -1,
    "отвратительно": -1,
    "кошмар": -1,
    "неудобный": -1,
    "неудобно": -1,
    "грязный": -1,
    "грязно": -1,
    "грубый": -1,
    "медленный": -1,
    "дорого": -1,
    "дороговизна": -1,
    "разочаровать": -1,
    "сломать": -1,
    "сломаться": -1,
    "проблема": -1,
    "недостаток": -1,
    "плохо": -1,
    "невкусный": -1,
    "ненавидеть": -1,
    "худший": -1,
    "слабый": -1,
    "шумный": -1,
    "вонять": -1,
    "жуткий": -1,
    "хамить": -1,
    "некачественный": -1,
    "некачественно": -1,
}

WORD_RE = re.compile(r"[а-яё]+", re.IGNORECASE)
CLAUSE_SPLIT_RE = re.compile(
    r"[.!?…;,:]+|\b(?:но\s*как|но|однако|зато|хотя)\b",
    re.IGNORECASE,
)
CONTRAST_RE = re.compile(r"\b(?:но\s*как|но|однако|зато|хотя)\b", re.IGNORECASE)
NEGATIONS = {"не", "ни", "нет", "без", "никогда", "никак"}
NEGATION_EXCEPTIONS = {"только", "просто"}
INTENSIFIERS = {"очень", "крайне", "чрезвычайно", "невероятно", "абсолютно"}
MORPH = pymorphy3.MorphAnalyzer()


def normalize_label(sentiment: str | None) -> str | None:
    """Преобразует метки корпуса в три класса задачи."""
    if sentiment in LABEL_TO_RUSSIAN:
        return sentiment
    if sentiment == "both":
        return "neutral"
    return None


def aggregate_aspect_sentiments(aspects: list[ET.Element]) -> str | None:
    """Голосует по аспектам Whole; при равенстве возвращает neutral."""
    votes = Counter(
        label
        for aspect in aspects
        if (label := normalize_label(aspect.get("sentiment"))) is not None
    )
    if not votes:
        return None

    largest_count = max(votes.values())
    winners = [label for label, count in votes.items() if count == largest_count]
    return winners[0] if len(winners) == 1 else "neutral"


def load_training_data(paths: tuple[Path, ...]) -> tuple[list[str], list[str]]:
    """Читает отзывы и их итоговые метки Whole из XML-файлов."""
    texts: list[str] = []
    labels: list[str] = []

    for path in paths:
        try:
            root = ET.parse(path).getroot()
        except (OSError, ET.ParseError) as error:
            raise RuntimeError(
                f"Не удалось прочитать обучающую выборку {path}: {error}"
            ) from error

        for review in root.findall(".//review"):
            text = (review.findtext("text") or "").strip()
            if not text:
                continue

            # Используем общую метку Whole, если она задана; иначе собираем ее
            # из аспектов Whole, которых в одном отзыве может быть несколько.
            category = next(
                (
                    item
                    for item in review.findall("./categories/category")
                    if item.get("name") == "Whole"
                ),
                None,
            )
            if category is not None:
                label = normalize_label(category.get("sentiment"))
            else:
                aspects = [
                    item
                    for item in review.findall("./aspects/aspect")
                    if item.get("category") == "Whole"
                ]
                label = aggregate_aspect_sentiments(aspects)

            if label is not None:
                texts.append(text)
                labels.append(label)

    if not texts:
        raise ValueError("В XML-файлах не найдено отзывов с текстом и меткой Whole.")
    if set(labels) != set(LABEL_TO_RUSSIAN):
        raise ValueError(
            "Для обучения нужны примеры всех трех классов; "
            f"найдены метки: {dict(Counter(labels))}"
        )
    return texts, labels


def _fit_classifier(texts: list[str], labels: list[str]) -> Pipeline:
    """Обучает логистическую регрессию на словных и символьных TF-IDF-признаках."""
    classifier = Pipeline(
        [
            (
                "features",
                # Словные, лемматизированные и символьные признаки дополняют друг
                # друга: это помогает учитывать формы слов и незнакомые варианты.
                FeatureUnion(
                    [
                        (
                            "words",
                            TfidfVectorizer(
                                lowercase=True,
                                ngram_range=(1, 2),
                                min_df=2,
                                sublinear_tf=True,
                            ),
                        ),
                        (
                            "lemmas",
                            TfidfVectorizer(
                                tokenizer=tokenize_lemmas,
                                token_pattern=None,
                                lowercase=False,
                                ngram_range=(1, 2),
                                min_df=2,
                                sublinear_tf=True,
                            ),
                        ),
                        (
                            "characters",
                            TfidfVectorizer(
                                analyzer="char_wb",
                                ngram_range=(3, 5),
                                min_df=2,
                                sublinear_tf=True,
                                max_features=100_000,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "logistic_regression",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    C=0.2,
                    random_state=42,
                ),
            ),
        ]
    )
    classifier.fit(texts, labels)
    return classifier


def train_classifier(paths: tuple[Path, ...] = TRAIN_FILES) -> Pipeline:
    """Загружает XML-выборки и обучает классификатор."""
    texts, labels = load_training_data(paths)
    return _fit_classifier(texts, labels)


@lru_cache(maxsize=32_768)
def lemmatize_word(word: str) -> str:
    """Возвращает нормальную форму русского слова, используя наиболее частый разбор."""
    return MORPH.parse(word.lower())[0].normal_form


def tokenize_lemmas(text: str) -> list[str]:
    """Токенизирует текст и приводит слова к леммам для классификатора."""
    return [lemmatize_word(word) for word in WORD_RE.findall(text)]


def _lexicon_polarity(word: str) -> int:
    return SENTIMENT_LEXICON.get(lemmatize_word(word), 0)


def score_rules(text: str) -> tuple[float, bool, bool, int]:
    """Возвращает нормированный балл, наличие оценок, контраст и число сигналов."""
    clause_scores: list[float] = []
    cue_count = 0

    # Сначала оцениваем каждую часть отдельно, затем усредняем: противоположные
    # сигналы могут взаимно компенсироваться.
    for clause in CLAUSE_SPLIT_RE.split(text):
        words = [word.lower() for word in WORD_RE.findall(clause)]
        cue_weights: dict[tuple[str, int], float] = {}

        for index, word in enumerate(words):
            lemma = lemmatize_word(word)
            polarity = SENTIMENT_LEXICON.get(lemma, 0)
            if not polarity:
                continue

            # Это локальная эвристика: проверяем отрицание и усилитель только
            # среди трех слов перед оценочным словом.
            context = words[max(0, index - 3) : index]
            if any(item in NEGATIONS for item in context):
                if not any(item in NEGATION_EXCEPTIONS for item in context):
                    polarity *= -1

            weight = 1.25 if any(item in INTENSIFIERS for item in context) else 1.0
            # Повтор одного и того же сигнала в клаузе не увеличивает его вес.
            cue = (lemma, polarity)
            cue_weights[cue] = max(cue_weights.get(cue, 0.0), weight)

        if cue_weights:
            cue_count += len(cue_weights)
            clause_scores.append(
                sum(polarity * weight for (_, polarity), weight in cue_weights.items())
                / len(cue_weights)
            )

    if not clause_scores:
        return 0.0, False, bool(CONTRAST_RE.search(text)), 0
    return (
        sum(clause_scores) / len(clause_scores),
        True,
        bool(CONTRAST_RE.search(text)),
        cue_count,
    )


def classify_text(text: str, classifier: Pipeline) -> str:
    """Сочетает вероятность классификатора с результатом словарных правил."""
    probabilities = classifier.predict_proba([text])[0]
    classes = classifier.classes_
    model_label = str(classes[probabilities.argmax()])
    rule_score, has_rule_evidence, has_contrast, cue_count = score_rules(text)

    # Без словарных сигналов или при сбалансированных правилах решение
    # остается за моделью, кроме явно слабой уверенности в контрастном тексте.
    if not has_rule_evidence:
        if text.rstrip().endswith("?") or probabilities.max() < 0.45:
            return "neutral"
        return model_label
    if has_contrast and abs(rule_score) < 0.05 and probabilities.max() < 0.4:
        return "neutral"
    if abs(rule_score) < 0.2:
        return model_label

    rule_label = "positive" if rule_score > 0 else "negative"
    # Для короткой фразы с одним сигналом отдаем приоритет словарному правилу,
    # чтобы уменьшить зависимость от общего предсказания модели.
    short_unambiguous_text = (
        not has_contrast
        and cue_count == 1
        and len(WORD_RE.findall(text)) <= 5
    )
    if (
        model_label == rule_label
        or probabilities.max() < 0.35
        or short_unambiguous_text
    ):
        return rule_label
    return model_label


def run_interactive(classifier: Pipeline) -> None:
    """Классифицирует введённые тексты, пока пользователь не выйдет."""
    print("Введите текст для классификации. Для выхода введите «выход».")
    while True:
        try:
            text = input("\nТекст> ").strip()
        except EOFError:
            break

        if text.lower() in {"выход", "exit", "q"}:
            break
        if not text:
            print("Введите непустой текст.")
            continue

        sentiment = classify_text(text, classifier)
        print(f"Тональность: {LABEL_TO_RUSSIAN[sentiment]}")


def main() -> None:
    texts, labels = load_training_data(TRAIN_FILES)
    classifier = _fit_classifier(texts, labels)
    print(f"Обучено отзывов: {len(texts)}")
    print(f"Распределение меток: {dict(Counter(labels))}")
    run_interactive(classifier)


if __name__ == "__main__":
    main()