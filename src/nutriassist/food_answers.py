"""Answers to "can I give this food to my child?" built from the food table, not written by the model.

The defence panel found that the model made things up about local foods: asked whether peas can be given to a child,
it answered with odd wording and invented details ("remove the stalks"). For the foods in the planner's table, the
answer is now assembled from data: the youngest age the food is suitable from (``planner_foods.csv``), how to
prepare it for its food group, and the nutrients it is actually rich in (the cleaned food table). The wording is a
fixed template in each language, reviewed once, so no answer is guessed.

It answers only when the question names exactly one table food and asks whether or when to give it; anything else
("how much iron is in beans?", "beans and rice for lunch?") still goes to reviewed answers or the model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .planner.catalogue import FoodCatalogue
from .terms import ILLNESSES, KeyTerms

ILLNESS_KEYS = frozenset(term.key for term in ILLNESSES)

# Asking whether or when a child can have a food ("can I give", "is it good", "when can he eat").
_ASKS_EN = re.compile(
    r"\b(?:can (?:i|we|you|my|she|he|a|the)\b|is (?:it|this|that)?\s*(?:good|safe|ok|okay|healthy|fine)\b|"
    r"(?:good|safe|ok|okay|healthy) for\b|when (?:can|should|to)\b|give|feed|eat|start|introduce)\b")
# NEEDS REVIEW: Kinyarwanda phrasings drafted by Claude.
_ASKS_RW = re.compile(
    r"(?:nshobora|yashobora|ashobora|twashobora|naha|namuha|guha|kumuha|yarya|arye|kurya|yatangira|atangira|"
    r"ni (?:byiza|nziza|meza|mwiza|bwiza)|ni (?:ryari|ryali)|ryari|biremewe|byemewe)")
_AGE = re.compile(r"(\d{1,2})\s*(?:-|\s)?\s*(?:months?|mo\b|m\b)|amezi\s*(\d{1,2})|(\d{1,2})\s*mezi")

# Rich in: per 100 g, from the cleaned food table. Thresholds roughly a tenth or more of a young child's daily need.
_RICH = [("iron_mg", 2.0, "iron", "ubutare"), ("protein_g", 5.0, "protein", "poroteyine"),
         ("calcium_mg", 100.0, "calcium", "kalisiyumu"), ("vitamin_c_mg", 20.0, "vitamin C", "vitamini C"),
         ("energy_kcal", 150.0, "energy", "ingufu")]

# How to prepare each WHO food group for a young child (WHO guiding principles for complementary feeding).
# NEEDS REVIEW: the Kinyarwanda sentences were drafted by Claude.
PREPARATION = {
    "grains_roots": (
        "Cook well and serve soft: as thick porridge or mashed for a baby, and in small soft pieces from about "
        "9 months.",
        "Biteke neza ubihe umwana byoroshye: igikoma kinoze cyangwa ibinombe ku ruhinja, n'uduce duto tworoshye "
        "guhera ku mezi 9."),
    "legumes_nuts": (
        "Cook until very soft, then mash, sieve or grind. Whole beans, peas or groundnuts can make a young child "
        "choke, so mash them well.",
        "Biteke kugeza byoroshye cyane, hanyuma ubinombe cyangwa ubisye. Ibishyimbo, amashaza cyangwa ubunyobwa "
        "bidaseye bishobora kuniga umwana muto, ni yo mpamvu ugomba kubinomba neza."),
    "flesh_foods": (
        "Cook right through, remove every bone, and mince or flake finely before mixing into the meal.",
        "Biteke bishye neza, ukuremo amagufa n'amahwa yose, hanyuma ubikatemo uduce duto cyane mbere yo kubivanga "
        "n'ibindi biryo."),
    "eggs": (
        "Cook the egg until the yolk is firm, then mash it.",
        "Teka igi kugeza umuhondo ukomeye, hanyuma urinombe."),
    "dairy": (
        "Give plain, without added sugar, from a clean cup or spoon.",
        "Bimuhe nta sukari wongeyemo, ukoresheje igikombe cyangwa ikiyiko gisukuye."),
    "vitamin_a_fruit_veg": (
        "Wash well. Cook leaves and vegetables until soft and mash them; peel fruit and mash it or give soft "
        "pieces.",
        "Bironge neza. Teka imboga kugeza zoroshye uzinombe; imbuto uzihate uzinombe cyangwa umuhe uduce "
        "tworoshye."),
    "other_fruit_veg": (
        "Wash well. Cook vegetables until soft and mash them; peel fruit and mash it or give soft pieces.",
        "Bironge neza. Teka imboga kugeza zoroshye uzinombe; imbuto uzihate uzinombe cyangwa umuhe uduce "
        "tworoshye."),
}

# NEEDS REVIEW: Kinyarwanda drafted by Claude.
TEXT = {
    "yes": ("Yes. {food} can be given to a child from {age} months.",
            "Yego. Umwana ashobora kurya {food} guhera ku mezi {age}."),
    "not_yet": ("Not yet: wait until {age} months to give {food}; your child is {child} months old.",
                "Ntabwo biragera: umwana ashobora kurya {food} guhera ku mezi {age}, kandi umwana wawe afite amezi "
                "{child}."),
    "breast_milk_only": ("Before 6 months a baby needs only breast milk, with no other food or water. {food} can be "
                         "started from {age} months.",
                         "Umwana utarageza ku mezi 6 akeneye amashereka gusa, nta bindi biryo cyangwa amazi. "
                         "Ashobora gutangira kurya {food} guhera ku mezi {age}."),
    "rich": ("This food is a good source of {nutrients}.", "Muri byo harimo {nutrients} nyinshi."),
    "close": ("Keep breastfeeding, and give a variety of foods every day.",
              "Komeza konsa, kandi umuhe ibiryo bitandukanye buri munsi."),
}


def _join(items: list[str], language: str) -> str:
    if len(items) <= 1:
        return "".join(items)
    if language == "rw":   # "na" + a vowel is written "n'": "poroteyine n'ingufu"
        last = ("n'" + items[-1]) if items[-1][:1].lower() in "aeiou" else ("na " + items[-1])
        return ", ".join(items[:-1]) + " " + last
    return ", ".join(items[:-1]) + " and " + items[-1]


@dataclass(frozen=True)
class FoodAnswer:
    food_key: str
    answer: str


class FoodAnswers:
    """Finds a question about giving one table food to a child and answers it from the table."""

    def __init__(self, catalogue: FoodCatalogue, key_terms: KeyTerms, food_ids: dict[str, str]) -> None:
        self.catalogue = catalogue
        self.key_terms = key_terms
        self.by_food_id = food_ids           # food_id from food_names_rw.csv -> planner key
        self._name_patterns = _names(catalogue)

    def _food_in(self, text: str) -> str | None:
        """The one table food the question names, or None (none, several, or an illness is also named)."""
        found = self.key_terms(text)
        if any(t in ILLNESS_KEYS for t in found.topics):
            return None
        keys, rest = set(), text
        for pattern, key in self._name_patterns:   # the table's own names first, longest first
            rest, count = pattern.subn(" ", rest)
            if count:
                keys.add(key)
        # Other foods named in the glossary but not in the table ("Can I give beans and ubugali?") count too.
        others = {t for t in self.key_terms(rest).topics if t not in self.by_food_id}
        keys |= {self.by_food_id[t] for t in self.key_terms(rest).topics if t in self.by_food_id}
        return next(iter(keys)) if len(keys) == 1 and not others else None

    @classmethod
    def load(cls) -> "FoodAnswers":
        import csv
        from pathlib import Path

        from .planner.catalogue import PLANNER_FOODS

        with Path(PLANNER_FOODS).open(encoding="utf-8") as handle:
            food_ids = {row["food_id"]: row["key"] for row in csv.DictReader(handle)}
        return cls(FoodCatalogue.load(), KeyTerms.load(), food_ids)

    def answer(self, question: str, language: str) -> FoodAnswer | None:
        text = question.lower()
        if not (_ASKS_RW if language == "rw" else _ASKS_EN).search(text) and not _ASKS_EN.search(text):
            return None
        key = self._food_in(text)
        if key is None:
            return None                      # no table food, several foods, or an illness: not this kind of question
        food = self.catalogue[key]
        i = 1 if language == "rw" else 0
        name = food.name(language)
        child = _child_age(text)
        if child is not None and child < 6:
            opening = TEXT["breast_milk_only"][i].format(food=name, age=max(6, food.min_age_months))
        elif child is not None and child < food.min_age_months:
            opening = TEXT["not_yet"][i].format(food=name, age=food.min_age_months, child=child)
        else:
            opening = TEXT["yes"][i].format(food=name, age=food.min_age_months)
        parts = [opening, PREPARATION[food.group][i]]
        rich = [names[i] for nutrient, threshold, *names in _RICH if food.per_100g.get(nutrient, 0.0) >= threshold]
        if rich:
            parts.append(TEXT["rich"][i].format(nutrients=_join(rich, language)))
        parts.append(TEXT["close"][i])
        text = " ".join(parts)
        # Capitalise each sentence: a food name can open one ("Green peas can be given...").
        text = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
        return FoodAnswer(food.key, text)


# Short names people use that the table's names do not contain.
EXTRA_NAMES = {"rice": "rice", "fish": "tilapia", "ifi": "tilapia", "amafi": "tilapia", "sweet potato": "sweet_potato",
               "sweet potatoes": "sweet_potato", "ibijumba": "sweet_potato", "orange sweet potato": "sweet_potato",
               "porridge": "maize_flour", "igikoma": "maize_flour", "eggs": "egg", "amagi": "egg", "bananas": "banana",
               "imineke": "banana", "mangoes": "mango", "oranges": "orange", "carrot": "carrots"}


def _names(catalogue: FoodCatalogue) -> list[tuple[re.Pattern, str]]:
    """Each food's English and Kinyarwanda names (without the bracketed notes), longest first."""
    names = {}
    for key in catalogue.keys:
        food = catalogue[key]
        for name in (food.name_en, food.name_rw):
            names[name.split("(")[0].strip().lower()] = key
    names.update(EXTRA_NAMES)
    return [(re.compile(rf"(?<![a-z']){re.escape(n)}(?![a-z])"), k) for n, k in sorted(names.items(), key=lambda kv: -len(kv[0]))]


def _child_age(text: str) -> int | None:
    match = _AGE.search(text)
    if not match:
        return None
    return int(next(g for g in match.groups() if g))
