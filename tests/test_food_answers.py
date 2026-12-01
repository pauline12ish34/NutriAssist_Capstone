"""Answers to "can I give this food?" come from the food table, not the model (defence panel: hallucination)."""

import pytest

from nutriassist.assistant import NutritionAssistant, ReplySource
from nutriassist.food_answers import FoodAnswers
from nutriassist.inference.scripted import ScriptedChatModel
from nutriassist.knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def foods():
    return FoodAnswers.load()


@pytest.fixture(scope="module")
def assistant(foods):
    return NutritionAssistant(ScriptedChatModel(lambda q: "made up"), knowledge=KnowledgeBase.load(), foods=foods)


@pytest.mark.parametrize("question, lang", [
    ("Can I give peas to my child?", "en"),
    ("naha umwana amashaza", "rw"),
    ("Umwana w'amezi 8 yarya amashaza?", "rw"),
    ("Ese nshobora guha baby wanjye peas?", "rw"),     # mixed Kinyarwanda and English
])
def test_peas_are_answered_from_the_table_in_both_languages(assistant, question, lang):
    reply = assistant.ask(question)
    assert reply.source is ReplySource.FOOD_TABLE and reply.language == lang
    assert "6" in reply.answer and "made up" not in reply.answer


def test_a_baby_under_6_months_gets_breast_milk_only(foods):
    answer = foods.answer("Can my 4 month old eat avocado?", "en").answer
    assert answer.startswith("Before 6 months a baby needs only breast milk")


def test_a_food_for_older_children_is_not_yet(foods):
    assert foods.answer("Can my 10 month old have sardines?", "en").answer.startswith("Not yet: wait until 12 months")


def test_nutrients_come_from_the_table(foods):
    assert "protein" in foods.answer("Can I give peas to my child?", "en").answer


@pytest.mark.parametrize("question", ["How much iron is in beans?", "My child has a fever", "What is malnutrition?"])
def test_other_questions_are_left_alone(foods, question):
    assert foods.answer(question, "en") is None


def test_reviewed_answers_and_safety_rules_still_come_first(assistant):
    assert assistant.ask("Can I give my child honey?").source is ReplySource.SAFETY_RULE
    assert assistant.ask("Is sombe good for my child?").source is ReplySource.REVIEWED


def test_kinyarwanda_joins_a_vowel_with_n_apostrophe(foods):
    assert "poroteyine n'ingufu" in foods.answer("Nshobora guha umwana igi?", "rw").answer
