"""Answer from the reviewed question-answer pairs when a question matches one of them.

The fine-tuned model writes poor Kinyarwanda (see ``docs/kinyarwanda.md``), but every Kinyarwanda
answer in ``qa_master.jsonl`` was approved by a native speaker. When a caregiver's question asks the
same thing as a stored question (or one of its paraphrases), the stored answer is returned word for
word. Matching is per language, by character n-gram TF-IDF cosine similarity: it copes with
Kinyarwanda prefixes and suffixes and needs no download. A multilingual sentence embedding (LaBSE)
can be averaged in, but on the validation questions it matched Kinyarwanda rewordings less often than
characters alone, so the app leaves it off (``docs/kinyarwanda.md``).

Questions built from one template differ only in a food, an illness or an age ("Garama 100
z'ibijumba..." vs "Garama 100 z'ibirayi...", "cough" vs "fever"), so they score high although their
answers differ. A match is therefore accepted only when both questions name the same foods and
illnesses and no conflicting numbers (:class:`~nutriassist.terms.KeyTerms`).
Below the threshold the app does not guess: it offers the closest reviewed questions as "Did you
mean...?" suggestions (:meth:`KnowledgeBase.suggest`), and the caregiver picks one. The threshold is
chosen on the validation split by ``scripts/evaluate_pipeline.py``.

Besides each pair's question and paraphrases, the index holds extra wordings approved in the wording
review (``nutriassist.qa_data.wording_review``) and the Gemini-drafted question wordings approved in
``nutriassist.qa_data.gemini_drafts``. They make matching recognise more ways of asking. The Gemini
wordings exist only for training-split pairs, so the held-out questions the evaluation asks stay unseen.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol, Sequence

import numpy as np

from .terms import FOOD_NAMES, KeyTerms

QA_MASTER = Path("data/QA_data/processed/qa_master.jsonl")
EXTRA_WORDINGS = Path("data/QA_data/processed/extra_wordings.jsonl")   # approved in the wording review
AUGMENTED = Path("data/QA_data/processed/augmented_rw.jsonl")           # approved Gemini drafts
# Other names of local dishes ("sombe", a short spelling of isombe; "ugali" and "umutsima" for ubugali): the
# defence panel found that "sombe" matched no reviewed answer and went to the model, which made things up.
LOCAL_NAMES = Path("data/QA_data/curated/local_name_wordings.jsonl")
DEFAULT_THRESHOLD = 0.75     # chosen on the validation split by scripts/evaluate_pipeline.py
EMBEDDING_MODEL = "sentence-transformers/LaBSE"


@dataclass(frozen=True)
class ReviewedPair:
    id: str
    lang: str
    category: str
    question: str
    answer: str
    group: str = ""            # the same pair in the other language has the same group


@dataclass(frozen=True)
class Match:
    pair: ReviewedPair
    matched_question: str      # the stored wording that matched: the question or one of its paraphrases
    score: float               # 0-1

    def is_confident(self, threshold: float) -> bool:
        return self.score >= threshold


class Embedder(Protocol):
    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        """One L2-normalised row per text."""


class SentenceEmbedder:
    """LaBSE sentence embeddings (needs ``sentence-transformers``; about 1.8 GB on first use)."""

    def __init__(self, model_name: str = EMBEDDING_MODEL, device: str = "cpu") -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        return self.model.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)


def load_extra_wordings(path: str | Path | None = EXTRA_WORDINGS) -> dict[str, list[str]]:
    """Approved extra wordings per pair id (none when the file does not exist yet).

    Reads the wording review's rows (``wordings``) and the Gemini review's rows (``questions``).
    """
    if path is None or not Path(path).exists():
        return {}
    wordings: dict[str, list[str]] = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            wordings.setdefault(row["id"], []).extend(row.get("wordings", row.get("questions", [])))
    return wordings


def load_pairs(path: str | Path = QA_MASTER, splits: Iterable[str] | None = None,
               paraphrase_splits: Iterable[str] | None = None,
               extra_wordings: str | Path | None = EXTRA_WORDINGS,
               augmented: str | Path | None = AUGMENTED,
               local_names: str | Path | None = LOCAL_NAMES) -> list[tuple[ReviewedPair, list[str]]]:
    """Reviewed pairs with the wordings to index for each.

    ``splits`` limits which pairs are loaded (all by default). Paraphrases are indexed only for pairs
    in ``paraphrase_splits`` (all by default): evaluation leaves out the val/test paraphrases, because
    they are the held-out questions it asks. An extra wording that repeats a left-out paraphrase is
    left out too.
    """
    splits = set(splits) if splits is not None else None
    paraphrase_splits = set(paraphrase_splits) if paraphrase_splits is not None else None
    extra = load_extra_wordings(extra_wordings)
    for source in (augmented, local_names):
        for pair_id, wordings in load_extra_wordings(source).items():
            extra.setdefault(pair_id, []).extend(wordings)
    pairs = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if splits is not None and row["split"] not in splits:
                continue
            pair = ReviewedPair(row["id"], row["lang"], row["category"], row["question"], row["answer"],
                                row.get("group", ""))
            paraphrases = row.get("paraphrases") or []
            wordings = [row["question"]]
            if paraphrase_splits is None or row["split"] in paraphrase_splits:
                wordings += paraphrases
                held_out = set()
            else:
                held_out = {p.strip().lower() for p in paraphrases}
            wordings += [w for w in extra.get(row["id"], []) if w.strip().lower() not in held_out]
            pairs.append((pair, list(dict.fromkeys(wordings))))
    return pairs


class _LanguageIndex:
    """The stored wordings of one language, as TF-IDF vectors and (optionally) embeddings."""

    def __init__(self, entries: list[tuple[ReviewedPair, str]], embedder: Embedder | None) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.entries = entries
        texts = [wording for _, wording in entries]
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, lowercase=True)
        self.tfidf = self.vectorizer.fit_transform(texts)
        self.embedder = embedder
        self.embeddings = embedder(texts) if embedder is not None else None

    def letters(self, question: str) -> np.ndarray:
        """Character n-gram similarity of ``question`` to every stored wording (0-1)."""
        return (self.vectorizer.transform([question]) @ self.tfidf.T).toarray()[0]

    def meaning(self, embedding: np.ndarray) -> np.ndarray:
        """Embedding similarity of a question to every stored wording (0-1)."""
        return np.clip(self.embeddings @ embedding, 0, 1)

    def best_per_group(self, embedding: np.ndarray) -> dict[str, float]:
        """The closest wording's meaning similarity for each pair group."""
        best: dict[str, float] = {}
        for (pair, _), score in zip(self.entries, self.meaning(embedding)):
            best[pair.group] = max(best.get(pair.group, 0.0), float(score))
        return best


class KnowledgeBase:
    """Finds the reviewed pair whose question best matches a caregiver's question.

    With an ``embedder`` (LaBSE), the score adds meaning to the character match, in both languages: a
    Kinyarwanda question is compared with the Kinyarwanda wordings and, through LaBSE's shared
    space, with the English wordings of the same pairs. LaBSE understands English better than
    Kinyarwanda, so the English side finds the right topic more often (``docs/kinyarwanda.md``).
    """

    def __init__(self, pairs: Sequence[tuple[ReviewedPair, Sequence[str]]], embedder: Embedder | None = None,
                 threshold: float = DEFAULT_THRESHOLD, key_terms: KeyTerms | None = None,
                 letters_weight: float = 0.5) -> None:
        self.threshold = threshold
        self.key_terms = key_terms
        self.embedder = embedder
        self.letters_weight = letters_weight   # with an embedder: the share of the score from characters
        by_language: dict[str, list[tuple[ReviewedPair, str]]] = {}
        for pair, wordings in pairs:
            by_language.setdefault(pair.lang, []).extend((pair, wording) for wording in wordings)
        self._indexes = {lang: _LanguageIndex(entries, embedder) for lang, entries in by_language.items()}

    def _scores(self, question: str, lang: str) -> np.ndarray:
        index = self._indexes[lang]
        letters = index.letters(question)
        if self.embedder is None:
            return letters
        embedding = self.embedder([question])[0]
        same = index.meaning(embedding)
        others = [i.best_per_group(embedding) for other, i in self._indexes.items() if other != lang]
        # A pair with no twin in the other language (or no group) keeps its own-language meaning.
        twin = np.array([max([o.get(pair.group, -1.0) for o in others if pair.group] or [-1.0])
                         for pair, _ in index.entries])
        meaning = np.where(twin >= 0, (same + twin) / 2, same)
        return self.letters_weight * letters + (1 - self.letters_weight) * meaning

    @classmethod
    def load(cls, path: str | Path = QA_MASTER, embedder: Embedder | None = None,
             threshold: float = DEFAULT_THRESHOLD, food_names: str | Path | None = FOOD_NAMES,
             letters_weight: float = 0.5, **filters) -> "KnowledgeBase":
        key_terms = KeyTerms.load(food_names) if food_names is not None else None
        return cls(load_pairs(path, **filters), embedder, threshold, key_terms, letters_weight)

    def __len__(self) -> int:
        return sum(len({pair.id for pair, _ in index.entries}) for index in self._indexes.values())

    def best(self, question: str, lang: str) -> Match | None:
        """The closest stored question in ``lang`` that names the same foods, illnesses and numbers, however weak the match."""
        index = self._indexes.get(lang)
        if index is None:
            return None
        scores = self._scores(question, lang)
        wanted = self.key_terms(question) if self.key_terms else None
        for i in np.argsort(-scores):
            pair, wording = index.entries[i]
            if wanted is None or self.key_terms(wording).agrees_with(wanted):
                return Match(pair, wording, float(scores[i]))
        return None

    def find(self, question: str, lang: str) -> Match | None:
        """The closest stored question if it scores at least the threshold, else ``None``."""
        match = self.best(question, lang)
        return match if match is not None and match.is_confident(self.threshold) else None

    def suggest(self, question: str, lang: str, k: int = 3, min_score: float = 0.25) -> list[Match]:
        """Up to ``k`` different reviewed pairs to offer as "Did you mean...?", best first.

        Questions on exactly the same foods and illnesses come first. A suggestion never brings in a
        food or illness the question does not name, and weak matches
        (below ``min_score``, e.g. sharing only "Ni ryari...") are never offered. The caregiver judges
        whether a suggestion fits, so this floor is lower than the threshold for answering directly.
        """
        index = self._indexes.get(lang)
        if index is None:
            return []
        scores = self._scores(question, lang)
        wanted = self.key_terms(question) if self.key_terms else None
        ranked = [i for i in np.argsort(-scores) if scores[i] >= min_score]
        if wanted is not None:
            terms = {i: self.key_terms(index.entries[i][1]) for i in ranked}
            ranked = [i for i in ranked if terms[i].fits_within(wanted)]
            ranked.sort(key=lambda i: not terms[i].agrees_with(wanted))  # same foods first; stable, so by score
        suggestions: list[Match] = []
        for i in ranked:
            pair, wording = index.entries[i]
            if all(pair.id != s.pair.id for s in suggestions):
                suggestions.append(Match(pair, wording, float(scores[i])))
            if len(suggestions) == k:
                break
        return suggestions
