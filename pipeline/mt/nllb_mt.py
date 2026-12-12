"""Baseline MT: NLLB-200 (distilled) via transformers.

Multilingual — one loaded model serves every direction in a launch pair, keyed by
NLLB language codes (see configs/pairs/*.yaml). This is the component that later
gets replaced/distilled per pair; see research/mamba_mt/ for architecture
experiments and training/ for per-pair distillation.
"""

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from pipeline.interfaces import MTModel

DEFAULT_MODEL = "facebook/nllb-200-distilled-600M"


class NllbTranslator(MTModel):
    def __init__(self, model_name: str = DEFAULT_MODEL, device: str = "cuda"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
        self.device = device

    def translate(self, text: str, src_lang: str, tgt_lang: str) -> str:
        """src_lang / tgt_lang are NLLB codes, e.g. 'eng_Latn', 'fra_Latn'."""
        self.tokenizer.src_lang = src_lang
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        forced_bos_token_id = self.tokenizer.convert_tokens_to_ids(tgt_lang)
        output = self.model.generate(**inputs, forced_bos_token_id=forced_bos_token_id)
        return self.tokenizer.batch_decode(output, skip_special_tokens=True)[0]
