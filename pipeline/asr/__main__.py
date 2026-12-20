"""Entry point for the ASR module."""

import argparse
from pipeline.asr.whisper_asr import WhisperAsr
from pipeline.languages import Language
from datasets import load_dataset
from loggy import logger
from pipeline.languages import languages


def main():

    parser = argparse.ArgumentParser(description="ASR module entry point")

    # Languages must be in TO_LANGUAGE_CODE - will be expanded
    parser.add_argument(
        "language", help="Language ISO code for evaluation", choices=languages.keys()
    )
    parser.add_argument("mode", choices=["dataset", "stream"])

    args = parser.parse_args()

    lang = Language(args.language)
    model = WhisperAsr()

    if args.mode == "dataset":
        # this is specific for google/fleurs

        ds = load_dataset("google/fleurs", lang.fleurs_code, split="test", streaming=True)
        ex = next(iter(ds))

        # transcription = model.transcribe(ex["audio"]["array"])
        audio = ex["audio"].get_all_samples().data[0].numpy()

        logger.info("REF: {ref}", ref=ex["transcription"])
        logger.info("HYP:{hyp}", hyp=model.transcribe(audio, language=lang.whisper_code))


if __name__ == "__main__":
    main()
