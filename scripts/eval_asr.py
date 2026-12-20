import argparse
import time

import numpy as np
from pipeline.languages import Language
from pipeline.asr.metrics import ErrorCounts, metric_dp
from pipeline.asr.whisper_asr import WhisperAsr
from datasets import load_dataset

from loggy import logger


def evaluate_asr(language: Language, model: WhisperAsr, n: int):
    """
    Evaluate an ASR model on a specified language and number of samples.

    Parameters:
    -----------
    language : Language
        The language object representing the language to evaluate.
    model : WhisperAsr
        The ASR model to evaluate.
    n : int
        The number of samples to evaluate.

    Returns:
    --------
    None

    """
    ds_lang = language.fleurs_code
    ds = load_dataset("google/fleurs", ds_lang, split="test", streaming=True)
    ec = ErrorCounts(hits=0, substitutions=0, insertions=0, deletions=0)
    times = []

    for i, ex in enumerate(ds):
        if i >= n:
            break
        audio = ex["audio"].get_all_samples().data[0].numpy()
        if i == 0:
            model.transcribe(audio, language=language.whisper_code)
        ref = ex["transcription"]
        st_time = time.perf_counter()
        hyp = model.transcribe(audio, language=language.whisper_code)
        times.append(time.perf_counter() - st_time)
        logger.info("REF: {ref}", ref=ref)
        logger.info("HYP: {hyp}", hyp=hyp)
        ec += metric_dp(ref, hyp, language=language)

    logger.info(
        "Mean Evaluation time per sample in {time:.2f} seconds+/-{std:.2f} "
        "\n RTF p90: {rtf_p90:.2f}",
        time=np.mean(times),
        std=np.std(times),
        rtf_p90=np.percentile(times, 90),
    )

    logger.info(
        "Word Error Rate: {wer}\n Match Error Rate: {mer}\n Word Information Preserved: {wip} \n Word Information Lost: {wil}",
        wer=ec.word_error_rate,
        mer=ec.match_error_rate,
        wip=ec.word_information_preserved,
        wil=ec.word_information_lost,
    )


def main():
    """
    Evaluate an ASR model on a specified language and number of samples.
    """
    parser = argparse.ArgumentParser(description="Evaluate ASR model")

    parser.add_argument("--lang", help="Language ISO code for evaluation")
    parser.add_argument("--model", default="distil-large-v3", help="ASR model to evaluate")
    parser.add_argument("--n", help="Number of samples to evaluate", type=int, default=10)

    args = parser.parse_args()
    lang = Language(iso_code=args.lang.lower().strip())
    model = WhisperAsr(model_name=args.model)
    logger.debug(
        "Language name: {name}\n Language code {code}\n Whisper code {whisper}",
        name=lang.name,
        code=lang.fleurs_code,
        whisper=lang.whisper_code,
    )
    evaluate_asr(lang, model, args.n)


if __name__ == "__main__":
    main()
