import re
import unicodedata

TABLE = str.maketrans({"\u00ad": None, "\u00a0": " ", "\u202f": " ", "'": "’"})


def clean_text(text: str) -> str:
    """
    Clean a text by normallizing it to NFC and removing unwanted characters
    (spaces, conditional hyphens, etc..)
    """
    text = unicodedata.normalize("NFC", text)
    text = text.translate(TABLE)
    text = re.sub(r"-\n+(?=[a-zà-öø-ÿœ])", "", text)
    text = re.sub(
        r"-\n+", "-", text
    )  # If a "-\n" is followed by a lowercase letter (including accents), it's deleted
    # (ex: mor-\nal -> moral)
    text = re.sub(r"\s+", " ", text)
    return text.strip()
