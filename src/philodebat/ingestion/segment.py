"""Splitting a paragraph in parts of, at most, `max_tokens` tokens of the encoder.

Sentences are never cut: a citation points to whole sentences.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from tokenizers import Tokenizer

Span = tuple[
    int, int
]  # [start, end) interval of characters or sentence indexes, depending on context

TokenOffsetter = Callable[
    [str], list[Span]
]  # text -> character span of each token, no special tokens


@dataclass(frozen=True)
class Segment:
    """A part of a paragraph."""

    sentence_range: Span
    """Covered sentences of the paragraph, [first, last + 1)."""
    char_span: Span
    """Character interval of the segment in the paragraph: from the start of its first sentence
    to the end of its last."""
    sentences: list[Span]
    """Character intervals of its sentences, relative to the segment (the first starts at 0)."""
    n_tokens: int
    """Sum of the tokens of its sentences."""
    oversized: bool
    """True if the segment is over `max_tokens` (single long sentence or atomic paragraph)."""


def sentence_token_counts(
    text: str, sentences: Sequence[Span], offsets: Sequence[Span]
) -> list[int]:
    """Number of tokens in each sentence, from the token offsets of the whole paragraph.

    A token counts for every sentence it overlaps (a token across two sentences counts for both).
    Special tokens, with offset (0, 0), overlap nothing and are ignored.
    """
    n_tokens = [0] * len(sentences)
    idx_sentence = 0

    for offset in offsets:
        # Get to the first sentence ending after the token start
        while idx_sentence < len(sentences) and sentences[idx_sentence][1] <= offset[0]:
            idx_sentence += 1
        if idx_sentence >= len(sentences):  # Token after the last sentence
            break

        # Count the token in every sentence it overlaps
        loc_idx = idx_sentence
        while (
            loc_idx < len(sentences)
            and offset[0] < sentences[loc_idx][1]
            and offset[1] > sentences[loc_idx][0]
        ):
            n_tokens[loc_idx] += 1
            loc_idx += 1

    return n_tokens


def pack_sentences(counts: Sequence[int], max_tokens: int, overlap: int = 1) -> list[Span]:
    """Pack consecutive sentences in groups of, at most, `max_tokens` tokens.

    Returns [first, last + 1) intervals of sentence indexes. A sentence over `max_tokens` is
    packed alone. The next pack starts with the `overlap` last sentences of the previous one,
    reduced (down to 0) until at least one new sentence fits.
    """
    if len(counts) == 0:
        return []

    pack_idx: list[Span] = []
    sum_token = 0
    first_idx = 0
    last_idx = 0
    while last_idx < len(counts):
        sum_token += counts[last_idx]

        if sum_token > max_tokens:
            if first_idx == last_idx:  # A single sentence over budget: packed alone
                pack_idx.append((first_idx, last_idx + 1))
                first_idx += 1
                sum_token = 0
            else:
                pack_idx.append((first_idx, last_idx))

                # Longest overlap that leaves room for the new sentence, never restarting
                # at or before the previous start
                chosen_overlap = 0
                for k in range(min(overlap, last_idx - first_idx - 1) + 1):
                    if sum(counts[last_idx - k : last_idx + 1]) <= max_tokens:
                        chosen_overlap = k

                # Restart the count at the first overlapping sentence
                first_idx = last_idx - chosen_overlap
                sum_token = sum(counts[first_idx : last_idx + 1])
        last_idx += 1

    if first_idx < len(counts):  # The last pack
        pack_idx.append((first_idx, len(counts)))

    return pack_idx


def segment_paragraph(
    text: str,
    paragraph_sentences: Sequence[Span],
    offsetter: TokenOffsetter,
    max_tokens: int = 400,
    overlap: int = 1,
    atomic: bool = False,
) -> list[Segment]:
    """Split a paragraph in segments.

    The paragraph is encoded once. An atomic paragraph (aphorism, maxim) is never split,
    even over `max_tokens`. A paragraph without sentence gives no segment.
    """
    if len(paragraph_sentences) == 0:
        return []

    offsets = offsetter(text)
    counts = sentence_token_counts(text, paragraph_sentences, offsets)

    # One pack for an atomic paragraph, packs of sentences otherwise
    packs = (
        [(0, len(paragraph_sentences))] if atomic else pack_sentences(counts, max_tokens, overlap)
    )

    segments = []
    for pack in packs:
        char_span = (paragraph_sentences[pack[0]][0], paragraph_sentences[pack[1] - 1][1])
        # Sentences relative to the segment text
        sentences = [
            (paragraph_sentences[s][0] - char_span[0], paragraph_sentences[s][1] - char_span[0])
            for s in range(*pack)
        ]
        n_tokens = sum(counts[pack[0] : pack[1]])
        segments.append(Segment(pack, char_span, sentences, n_tokens, n_tokens > max_tokens))

    return segments


def load_offsetter(model_name: str) -> TokenOffsetter:
    """Create a `TokenOffsetter` from the tokenizer of a model (package `tokenizers`).

    The tokenizer is loaded once, then reused at each call.
    """
    tok = Tokenizer.from_pretrained(model_name)

    def token_offsetter(text: str) -> list[Span]:
        return tok.encode(text, add_special_tokens=False).offsets

    return token_offsetter
