import csv

from dataclasses import dataclass
from pathlib import Path


languages_csv = Path(__file__).parent / "resources/language_codes.csv"
with open(languages_csv, newline="", encoding="utf-8") as csvfile:
    reader = csv.DictReader(csvfile)
    languages = {row["iso_code"]: row for row in list(reader)}


@dataclass(frozen=True)
class Language:

    iso_code: str

    def __post_init__(self):
        if not self.iso_code:
            raise ValueError("Language ISO code must be provided")

        if self.iso_code not in languages:
            raise ValueError(f"Language ISO code '{self.iso_code}' is not supported")

    # capabilities: list[WhisperCapabilities] | None = None
    # prefer_cer: bool = False

    @property
    def name(self) -> str:
        return languages.get(self.iso_code, {}).get("name", "").lower().strip()

    @property
    def whisper_code(self) -> str:
        return self.iso_code

    @property
    def fleurs_code(
        self,
    ):
        return languages.get(self.iso_code, {}).get("fleurs_config")
