import unittest

import numpy as np

import main7


class FixedClassifier:
    classes_ = np.array(["negative", "neutral", "positive"])

    def __init__(self, label: str, confidence: float = 0.8):
        remainder = (1 - confidence) / 2
        probabilities = {
            "negative": remainder,
            "neutral": remainder,
            "positive": remainder,
        }
        probabilities[label] = confidence
        self.probabilities = np.array(
            [[probabilities[item] for item in self.classes_]]
        )

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.probabilities


class SentimentRuleTests(unittest.TestCase):
    def test_exact_lemmas_avoid_prefix_collisions(self):
        for word in ("радиатор", "радуга", "дорога", "вон"):
            with self.subTest(word=word):
                self.assertEqual(main7._lexicon_polarity(word), 0)

        self.assertEqual(main7._lexicon_polarity("рад"), 1)
        self.assertEqual(main7._lexicon_polarity("отличного"), 1)
        self.assertEqual(main7._lexicon_polarity("плохо"), -1)
        self.assertEqual(main7._lexicon_polarity("дорого"), -1)

    def test_contradictory_clauses_become_neutral(self):
        text = "плохой отель, но как же мой друг хорош хорош"
        score, has_evidence, has_contrast, _ = main7.score_rules(text)

        self.assertTrue(has_evidence)
        self.assertTrue(has_contrast)
        self.assertEqual(score, 0)
        self.assertEqual(
            main7.classify_text(text, FixedClassifier("positive", 0.38)),
            "neutral",
        )

    def test_repeated_word_does_not_increase_clause_weight(self):
        once, _, _, once_count = main7.score_rules("отель ужасный, но друг хорош")
        repeated, _, _, repeated_count = main7.score_rules(
            "отель ужасный, но друг хорош хорош"
        )
        self.assertEqual(once, repeated)
        self.assertEqual(once_count, repeated_count)

    def test_question_mark_does_not_change_rule_polarity(self):
        without_question, _, _, _ = main7.score_rules("отличный отель")
        with_question, _, _, _ = main7.score_rules("отличный отель?")
        self.assertEqual(without_question, with_question)

    def test_unemotional_question_is_neutral(self):
        text = "Подскажите, а доставка есть?"
        self.assertEqual(
            main7.classify_text(text, FixedClassifier("positive")),
            "neutral",
        )

    def test_attached_contrast_word_is_recognized(self):
        text = "плохой отель, нокак же я хорош"
        score, has_evidence, has_contrast, _ = main7.score_rules(text)

        self.assertTrue(has_evidence)
        self.assertTrue(has_contrast)
        self.assertEqual(score, 0)
        self.assertEqual(
            main7.classify_text(text, FixedClassifier("positive", 0.38)),
            "neutral",
        )

    def test_uncertain_model_without_rule_evidence_defaults_to_neutral(self):
        text = "Вася сразу заметил большой дом."
        self.assertEqual(
            main7.classify_text(text, FixedClassifier("positive", confidence=0.44)),
            "neutral",
        )

    def test_clear_positive_and_negative_phrases(self):
        self.assertEqual(
            main7.classify_text(
                "В целом неплохо, я был хорошо",
                FixedClassifier("positive"),
            ),
            "positive",
        )
        self.assertEqual(
            main7.classify_text(
                "Ужасный отель",
                FixedClassifier("positive"),
            ),
            "negative",
        )


if __name__ == "__main__":
    unittest.main()
