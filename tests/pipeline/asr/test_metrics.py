import pytest
from pipeline.asr.metrics import metric_dp, ErrorCounts

# ---- WER through the full DP (ref, hyp, expected WER) -------------------
# Words are plain lowercase nouns/verbs so the English normalizer leaves them alone.
WER_CASES = [
    # no matches: 3 subs / 3 ref words
    ("cat dog bird", "red green blue", 1.0),
    # no matches, hyp longer: 2 subs + 1 ins / 2 ref words
    ("cat dog", "red green blue", 1.5),
    # all hits
    ("the cat sat on the mat", "the cat sat on the mat", 0.0),
    # dels + subs: H5 S1 D1 / 7
    ("the cat sit on the big mat", "the cat sat on the mat", 2 / 7),
    # subs + ins: H5 S1 I1 / 6
    ("the cat sat on the mat", "the cat sit on the big mat", 2 / 6),
    # ins + dels with no subs (separated by hits): H3 D1 I1 / 4
    ("cat sat on mat", "sat on mat down", 2 / 4),
    # leftover handling at the border (regression for the backtrace bugs)
    ("cat", "big red cat", 2.0),  # H1 I2 / 1
    ("big cat", "cat", 0.5),  # H1 D1 / 2
    # empty strings
    ("", "", 0.0),
    ("cat dog bird", "", 1.0),  # 3 dels / 3
    ("", "cat dog bird", 3.0),  # 3 ins / max(1, 0)
]


@pytest.mark.parametrize("ref,hyp,expected", WER_CASES)
def test_wer(ref, hyp, expected):
    assert metric_dp(ref, hyp).word_error_rate == pytest.approx(expected)


def test_wer_is_not_symmetric():
    a, b = "the cat sit on the big mat", "the cat sat on the mat"

    assert metric_dp(a, b).word_error_rate == pytest.approx(2 / 7)
    assert metric_dp(b, a).word_error_rate == pytest.approx(2 / 6)


# ---- MER / WIP / WIL from counts: (H, S, I, D) -> (MER, WIP, WIL) -------
# Argument order matches the functions: hits, substitutions, insertions, deletions.
COUNT_CASES = [
    # no matches, H=0, S=3
    (0, 3, 0, 0, 1.0, 0.0, 1.0),
    # no matches, hyp longer, H=0, S=2, I=1
    (0, 2, 1, 0, 1.0, 0.0, 1.0),
    # all hits
    (6, 0, 0, 0, 0.0, 1.0, 0.0),
    # dels + subs: H5 S1 D1
    (5, 1, 0, 1, 2 / 7, (5 / 7) * (5 / 6), 1 - (5 / 7) * (5 / 6)),
    # subs + ins: H5 S1 I1
    (5, 1, 1, 0, 2 / 7, (5 / 6) * (5 / 7), 1 - (5 / 6) * (5 / 7)),
    # ins + dels: H3 I1 D1
    (3, 0, 1, 1, 2 / 5, (3 / 4) * (3 / 4), 1 - (3 / 4) * (3 / 4)),
    # reference empty, hyp has 3 insertions
    (0, 0, 3, 0, 1.0, 0.0, 1.0),
    # hypothesis empty, 3 deletions
    (0, 0, 0, 3, 1.0, 0.0, 1.0),
    # both empty: documented conventions
    (0, 0, 0, 0, 0.0, 1.0, 0.0),
]


@pytest.mark.parametrize("h,s,i,d,mer,wip,wil", COUNT_CASES)
def test_mer_wip_wil(h, s, i, d, mer, wip, wil):
    ec = ErrorCounts(hits=h, substitutions=s, insertions=i, deletions=d)
    assert ec.match_error_rate == pytest.approx(mer)
    assert ec.word_information_preserved == pytest.approx(wip)
    assert ec.word_information_lost == pytest.approx(wil)


def test_mer_bounded_while_wer_is_not():
    # ref "cat" vs hyp "big red cat": WER 2.0 but MER = 2/3

    ec = metric_dp("cat", "big red cat")
    assert ec.word_error_rate == pytest.approx(2.0)
    assert ec.match_error_rate == pytest.approx(2 / 3)
