from whisper_normalizer import Normalizer
from ..languages import Language

import numpy as np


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
def text_norm(
    text: str, 
    expected_language: Language | str = "en", 
) -> str:
    """
    Whisper's English normaliser has become the de facto standard: lowercase, strip punctuation, standardise numbers and spellings. Normalisation alone can move WER by several points, so always say which one you use

    Once the text is normalized, it's only left with spaces, and so a simple split on spaces can be used to tokenize words for WER calculation.
    """
    normalizer = Normalizer(expected_language.whisper_code if isinstance(expected_language, Language) else expected_language)
    return normalizer.normalizer(text).strip().split() 


def char_error_rate(reference: str, hypothesis: str) -> float:
    """
    CER = (substitutions + deletions + insertions) / number of characters in reference
    
    For languages like Chinese, Japanese, Thai and other unsegmented languages.. 
    
    Parameters
    ----------
    reference : str
        The ground truth text.
    hypothesis : str
        The predicted text.

    Returns
    -------
    float
        The character error rate.
    """
    pass 


def word_error_rate(n_ref: int, substitutions: int, insertions: int, deletions: int) -> float: 
    """
    Parameters
    ----------
    hits : int
        The number of correctly predicted words.
    n_ref : int
        The number of words in the reference.
    substitutions : int
        The number of substitutions.
    insertions : int
        The number of insertions.
    deletions : int
        The number of deletions.

    Returns
    -------
    float
        The word error rate.
    """
    return (substitutions + deletions + insertions) / max(1, n_ref)

def match_error_rate(hits, substitutions, insertions, deletions) -> float:
    """
    MER = (S + D + I) / (H + S + D + I). Bounded to [0, 1].
    Parameters
    ----------
    hits : int
        The number of correctly predicted words.
    substitutions : int
        The number of substitutions.
    insertions : int
        The number of insertions.
    deletions : int
        The number of deletions.

    Returns
    -------
    float
        The match error rate.
    """
    errors = substitutions + deletions + insertions
    return errors / max(1, hits + errors)


def word_information_preserved(hits, substitutions, insertions, deletions) -> float:
    """
    WIP = (H / N_ref) * (H / N_hyp). 1 is perfect.

    Parameters
    ----------
    hits : int
        The number of correctly predicted words.
    substitutions : int
        The number of substitutions.
    insertions : int
        The number of insertions.
    deletions : int
        The number of deletions.

    Returns
    -------
    float
        The word information preserved.
    """
    n_ref = hits + substitutions + deletions
    n_hyp = hits + substitutions + insertions
    if n_ref == 0 and n_hyp == 0:
        return 1.0   # both empty: nothing to lose
    if n_ref == 0 or n_hyp == 0:
        return 0.0   # one side empty: no information preserved
    return (hits / n_ref) * (hits / n_hyp)


def word_information_lost(hits, substitutions, insertions, deletions) -> float:
    """
    WIL = 1 - WIP.
    
    Parameters
    ----------
    hits : int
        The number of correctly predicted words.
    substitutions : int
        The number of substitutions.
    insertions : int
        The number of insertions.
    deletions : int
        The number of deletions.

    Returns
    -------
    float
        The word information lost.
    """
    return 1.0 - word_information_preserved(hits, substitutions, insertions, deletions)


def metric_dp(
    reference: str, 
    hypothesis: str, 
    language: Language | str = "en",
    verbose: bool = False,
) -> float:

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
    float
        The word error rate.
    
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
                        D[i - 1][j - 1] + 1,  # consumed both ref and hyp with no match, substitution.
                        D[i][j - 1] + 1,  # consumed a hyp word with no ref word, insertion.
                        D[i - 1][j] + 1   # consumed a ref word with no hyp word,deletion.
                    ],
                    dtype=np.int32
                )
                D[i][j] = min(check)


    # Backtrace to figure ot where the costs came from starting from the last cell 
    i = len(norm_ref) 
    j = len(norm_hyp) 

    hits, subs, ins, dels = 0, 0, 0, 0

    if not i:
        ins += j
        return word_error_rate(0, 0, ins, 0)

    if not j: 
        dels += i
        return word_error_rate(i, 0, 0, dels)

    path_taken = []
    while (i >= 0) and (j >= 0):
        path_taken.append((i, j))
        print(f"Backtrace at i={i}, j={j}")
        check = np.array(
            [
                D[i - 1][j - 1] + 1,  # substitution
                D[i][j - 1] + 1,      # insertion
                D[i - 1][j] + 1       # deletion
            ],
            dtype=np.int32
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
            ins+=j 
            break
        elif j == 0:
            dels+=i
            break

    if verbose:
        print(f"Final counts - hits: {hits}, subs: {subs}, ins: {ins}, dels: {dels}")

    n_ref = hits + subs + dels 
    assert n_ref == len(norm_ref), f"Counted n_ref ({n_ref}) does not match length of norm_ref ({len(norm_ref)})"
    assert subs + ins + dels == D[len(norm_ref)][len(norm_hyp)], f"Counted edits ({subs + ins + dels}) do not match final cell in D ({D[len(norm_ref)][len(norm_hyp)]})"
    wer = word_error_rate(n_ref, subs, ins, dels)
    mer = match_error_rate(hits, subs, ins, dels)
    wil = word_information_lost(hits, subs, ins, dels)
    return wer, mer, wil
