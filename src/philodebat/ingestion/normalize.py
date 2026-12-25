import re

OLD_SPELLINGS = {
    # plurals in -ans / -ens
    "méchans": "méchants",
    "enfans": "enfants",
    "puissans": "puissants",
    "ignorans": "ignorants",
    "savans": "savants",
    "vivans": "vivants",
    "habitans": "habitants",
    "assistans": "assistants",
    "importans": "importants",
    "penchans": "penchants",
    "vacans": "vacants",
    "tempérans": "tempérants",
    "jugemens": "jugements",
    "alimens": "aliments",
    "argumens": "arguments",
    "sentimens": "sentiments",
    "tourmens": "tourments",
    "vêtemens": "vêtements",
    "châtimens": "châtiments",
    "raisonnemens": "raisonnements",
    "fondemens": "fondements",
    "momens": "moments",
    "commencemens": "commencements",
    "fragmens": "fragments",
    "différens": "différents",
    "présens": "présents",
    "précédens": "précédents",
    "excellens": "excellents",
    "innocens": "innocents",
    "intelligens": "intelligents",
    "accidens": "accidents",
    "parens": "parents",
    "expédiens": "expédients",
    # accents and letters
    "poëte": "poète",
    "poëtes": "poètes",
    "poëme": "poème",
    "poëmes": "poèmes",
    "siége": "siège",
    "collége": "collège",
    "rhythme": "rythme",
    "connait": "connaît",
    "reconnait": "reconnaît",
    "plait": "plaît",
    "ambiguité": "ambiguïté",
    # older forms
    "estoit": "était",
    "étoit": "était",
    "étoient": "étaient",
    "avoit": "avait",
    "avoient": "avaient",
    "seroit": "serait",
    "loix": "lois",
    "tems": "temps",
    "foible": "faible",
    "foiblesse": "faiblesse",
    "connoître": "connaître",
    "connoissance": "connaissance",
    "paroître": "paraître",
    "sçavoir": "savoir",
}

CHARACTERS = str.maketrans({"œ": "oe", "æ": "ae", "’": " ", "'": " "})


def normalize_for_index(text: str) -> str:
    """Normalize texts by removing ligatures, spaces, and translate to modern french.
    It prepares the text for BM25
    """
    text = text.lower()
    text = re.sub(r"\w+", lambda m: OLD_SPELLINGS.get(m[0], m[0]), text)
    text = text.translate(CHARACTERS)
    text = re.sub(r"\s+", " ", text)
    return text.strip()
