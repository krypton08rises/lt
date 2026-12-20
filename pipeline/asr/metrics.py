from whisper_normalizer import Normalizer
from ..languages import Language

import numpy as np

from loggy import logger
from pydantic import BaseModel, model_validator

"""
WER for all intents and purposes is word level levenshtein distance, calculated with a dynamic programming algorithm.

The rows are reference text, and the columns are hypothesis text.
as you loop through the matrix and pick the minimum cost at each cell, cost being number of edits (substitutions, insertions, deletions) from cells above, to the left, and diagonally above-left.



WER = (substitutions + deletions + insertions) / n_ref
n_ref = H + S + D
n_hyp = H + S + I
MER = (S+D+I) / (H+S+D+I)


Substitutions are hard to tell programmatically without alignment.

Range: >0
          ∅  the cat sit  on the big mat
      ∅   0   1   2   3   4   5   6   7
the   1    1   0   1   2   3   4   5   6
cat   2    2   1   0   1   2   3   4   5
sat   3    3   2   1   1   2   3   4   5
on    4    4   3   2   2   1   2   3   4
the   5    5   4   3   3   2   1   2   3
mat   6    6   5   4   4   3   2   2   2
"""


class ErrorCounts(BaseModel):
    hits: int
    substitutions: int
    insertions: int
    deletions: int

    def __add__(self, other: "ErrorCounts") -> "ErrorCounts":
        return ErrorCounts(
            hits=self.hits + other.hits,
            substitutions=self.substitutions + other.substitutions,
            insertions=self.insertions + other.insertions,
            deletions=self.deletions + other.deletions,
        )

    @model_validator(mode="before")
    def check_non_negative(cls, values):
        for field in ["hits", "substitutions", "insertions", "deletions"]:
            if values.get(field, 0) < 0:
                raise ValueError(f"{field} must be non-negative")
        return values

    @property
    def n_ref(self) -> int:
        return self.hits + self.substitutions + self.deletions

    @property
    def n_hyp(self) -> int:
        return self.hits + self.substitutions + self.insertions

    @property
    def word_error_rate(self) -> float:
        return (self.substitutions + self.deletions + self.insertions) / max(1, self.n_ref)

    @property
    def match_error_rate(self) -> float:
        errors = self.substitutions + self.deletions + self.insertions
        return errors / max(1, self.hits + errors)

    @property
    def word_information_preserved(self) -> float:
        if self.n_ref == 0 and self.n_hyp == 0:
            return 1.0
        if self.n_ref == 0 or self.n_hyp == 0:
            return 0.0
        return (self.hits) / max(1, self.n_ref) * (self.hits / max(1, self.n_hyp))

    @property
    def word_information_lost(self) -> float:
        return 1 - self.word_information_preserved


def text_norm(
    text: str,
    expected_language: Language | str = "en",
) -> str:
    """
    Whisper's English normaliser has become the de facto standard: lowercase, strip punctuation, standardise numbers and spellings. Normalisation alone can move WER by several points, so always say which one you use

    Once the text is normalized, it's only left with spaces, and so a simple split on spaces can be used to tokenize words for WER calculation.
    """
    normalizer = Normalizer(
        expected_language.whisper_code
        if isinstance(expected_language, Language)
        else expected_language
    )
    return normalizer.normalizer(text).strip().split()


def metric_dp(
    reference: str,
    hypothesis: str,
    language: Language | str = "en",
    verbose: bool = False,
) -> ErrorCounts:
    """
    Example reference: the cat sit on the big mat
    Example hypothesis: the cat sat on the mat

    Example calculation:
        hits = 5, subs = 1, ins = 0, dels = 1
        wer = (substitutions + deletions + insertions) / (hits + substitutions + deletions) = 2/7 = .286

    Parameters
    ----------
    reference : str
        The ground truth text.
    hypothesis : str
        The predicted text.
    language : Language | str, optional
        The language of the text, by default "en".
    verbose : bool, optional
        Whether to print detailed backtrace information, by default False.

    Returns
    -------
    ErrorCount
        An instance of ErrorCounts containing the hits, substitutions, insertions, and deletions.
    """
    norm_ref = text_norm(reference, language)
    norm_hyp = text_norm(hypothesis, language)

    D = [[0] * (len(norm_hyp) + 1) for _ in range(len(norm_ref) + 1)]

    for i in range(len(norm_ref) + 1):
        D[i][0] = i
    for j in range(len(norm_hyp) + 1):
        D[0][j] = j

    # i is reference (true) sequence, j is hypothesis (predicted) sequence.
    for i in range(1, len(norm_ref) + 1):
        for j in range(1, len(norm_hyp) + 1):
            if norm_ref[i - 1] == norm_hyp[j - 1]:
                D[i][j] = D[i - 1][j - 1]
            else:
                check = np.array(
                    [
                        D[i - 1][j - 1]
                        + 1,  # consumed both ref and hyp with no match, substitution.
                        D[i][j - 1] + 1,  # consumed a hyp word with no ref word, insertion.
                        D[i - 1][j] + 1,  # consumed a ref word with no hyp word,deletion.
                    ],
                    dtype=np.int32,
                )
                D[i][j] = min(check)

    # Backtrace to figure ot where the costs came from starting from the last cell
    i = len(norm_ref)
    j = len(norm_hyp)

    hits, subs, ins, dels = 0, 0, 0, 0

    if not i:
        ins += j
        return ErrorCounts(hits=0, substitutions=0, insertions=ins, deletions=0)

    if not j:
        dels += i
        return ErrorCounts(hits=0, substitutions=0, insertions=0, deletions=dels)

    path_taken = []
    while (i >= 0) and (j >= 0):
        path_taken.append((i, j))
        check = np.array(
            [
                D[i - 1][j - 1] + 1,  # substitution
                D[i][j - 1] + 1,  # insertion
                D[i - 1][j] + 1,  # deletion
            ],
            dtype=np.int32,
        )
        min_check = min(check)
        if D[i][j] == D[i - 1][j - 1] and norm_ref[i - 1] == norm_hyp[j - 1]:
            hits += 1
            i -= 1
            j -= 1
        elif min_check == D[i - 1][j - 1] + 1:
            subs += 1
            i -= 1
            j -= 1
        elif min_check == D[i][j - 1] + 1:
            ins += 1
            j -= 1
        elif min_check == D[i - 1][j] + 1:
            dels += 1
            i -= 1

        if i == 0 and j == 0:
            break
        elif i == 0:
            ins += j
            break
        elif j == 0:
            dels += i
            break

    if verbose:
        logger.debug(f"Final counts - hits: {hits}, subs: {subs}, ins: {ins}, dels: {dels}")

    n_ref = hits + subs + dels
    assert n_ref == len(
        norm_ref
    ), f"Counted n_ref ({n_ref}) does not match length of norm_ref ({len(norm_ref)})"
    assert (
        subs + ins + dels == D[len(norm_ref)][len(norm_hyp)]
    ), f"Counted edits ({subs + ins + dels}) do not match final cell in D ({D[len(norm_ref)][len(norm_hyp)]})"

    return ErrorCounts(hits=hits, substitutions=subs, insertions=ins, deletions=dels)
