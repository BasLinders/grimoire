"""Byte-level primitives shared by the BPE tokenizer.

* The GPT-2 style byte <-> character maps that let every UTF-8 byte be
  represented as one printable character inside a BPE symbol string.
* ``IncrementalDecoder``, the token-at-a-time streaming counterpart to
  ``BytePairEncoder.decode`` (built via ``BytePairEncoder.incremental_decoder()``).

Kept separate from ``bpe.py`` so the encoder module holds only training,
encoding and (de)serialization.  ``IncrementalDecoder`` is re-exported from
``bpe`` for backward compatibility.
"""

from typing import TYPE_CHECKING

from grimoire_ai.llm.tokenizer.special_tokens import SPECIAL_TOKEN_TO_ID

if TYPE_CHECKING:
    from grimoire_ai.llm.tokenizer.bpe import BytePairEncoder



def _bytes_to_chars(b: bytes) -> list[str]:
    """Convert a byte sequence to a list of single-character base symbols.

    Each byte value 0–255 is mapped to a unique printable Unicode character
    so it can be stored in a plain string and manipulated as a character.
    The mapping used here is the same one GPT-2 uses: bytes in the printable
    ASCII range map to themselves; the remaining 94 bytes map to the
    Unicode block starting at U+0100.

    Args:
        b: Raw bytes to convert.

    Returns:
        A list where each element is a one-character string representing
        one byte from the input.
    """
    return [_BYTE_TO_CHAR[byte] for byte in b]


def _build_byte_char_maps() -> tuple[dict[int, str], dict[str, int]]:
    """Build bidirectional maps between byte values (0-255) and characters.

    Printable ASCII characters (33–126 and 161–172, 174–255) map to
    themselves. The remaining bytes map sequentially to characters
    starting at U+0100 so every byte has a unique, unambiguous
    character representation.

    Returns:
        A tuple ``(byte_to_char, char_to_byte)`` where each is a dict
        covering all 256 possible byte values.
    """
    bs: list[int] = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs: list[int] = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    byte_to_char = {b: chr(c) for b, c in zip(bs, cs)}
    char_to_byte = {chr(c): b for b, c in zip(bs, cs)}
    return byte_to_char, char_to_byte


_BYTE_TO_CHAR, _CHAR_TO_BYTE = _build_byte_char_maps()


class IncrementalDecoder:
    """Stateful, token-at-a-time counterpart to ``BytePairEncoder.decode``.

    Built via ``BytePairEncoder.incremental_decoder()`` rather than directly.
    Feed it one new token id per call with ``push()``; it returns only the
    text that has newly become safe to emit, instead of requiring the whole
    id list to be re-decoded from scratch on every call.

    Why "safe to emit" needs tracking at all
    -----------------------------------------
    ``decode``'s symbols are byte-level: a single UTF-8 character can be
    split across two adjacent token ids (their merge boundaries don't have
    to land on character boundaries). Decoding each token's bytes the moment
    it arrives, in isolation, could try to decode a truncated multi-byte
    sequence. ``push`` instead buffers new bytes and only emits the longest
    *complete* UTF-8 prefix of what's buffered, holding back any trailing
    incomplete sequence for the next call (or a final flush).

    Why this is safe to split across calls at all
    ------------------------------------------------
    UTF-8 is a self-synchronizing encoding: if a byte string ``A`` decodes
    cleanly on its own (ends exactly on a character boundary), then
    ``decode(A + B) == decode(A) + decode(B)`` for any continuation ``B``.
    So flushing eagerly, as soon as the buffered bytes happen to form
    complete characters, produces exactly the same final text as
    accumulating every byte and decoding once at the end — just spread
    across many cheap calls instead of one that redoes all earlier work.
    """

    def __init__(self, encoder: "BytePairEncoder") -> None:
        self._decoder_table = encoder._decoder
        self._byte_buf: list[int] = []

    def push(self, token_id: int) -> str:
        """Feed one new token id. Returns newly-safe-to-emit text (maybe "")."""
        symbol = self._decoder_table.get(token_id)
        if symbol is None:
            return ""
        if symbol in SPECIAL_TOKEN_TO_ID:
            # A special token id is never part of a byte sequence itself, so
            # flush whatever's pending (errors="replace" only matters if a
            # genuinely incomplete sequence was still buffered at this exact
            # point -- same fallback decode() itself uses) then pass the
            # special token's literal string straight through.
            return self._flush(errors="replace") + symbol
        for char in symbol:
            self._byte_buf.append(_CHAR_TO_BYTE[char])
        return self._flush(errors="strict")

    def finish(self) -> str:
        """Flush any still-buffered (necessarily incomplete) trailing bytes.

        Call once after the last ``push()`` — mirrors the ``errors="replace"``
        fallback ``decode()`` applies to a genuinely truncated final sequence.
        """
        return self._flush(errors="replace")

    def preview_pending(self) -> str:
        """Peek at the currently-buffered (not yet committed) bytes as text.

        Unlike ``push()``/``finish()``, this never mutates state or clears
        the buffer — repeated calls are safe and cheap (at most a few bytes
        are ever pending). Decodes with ``errors="replace"``, so a genuinely
        incomplete trailing sequence previews as a placeholder character
        rather than raising. Intended for callers that need a full-text view
        that matches what ``decode()`` would give if called fresh right now
        — e.g. text a regex is matched against every step — as opposed to
        ``push()``'s stricter "only ever emit complete characters" guarantee,
        which is what streaming *display* text needs instead.
        """
        if not self._byte_buf:
            return ""
        return bytes(self._byte_buf).decode("utf-8", errors="replace")

    def _flush(self, errors: str) -> str:
        if not self._byte_buf:
            return ""
        data = bytes(self._byte_buf)
        if errors == "replace":
            self._byte_buf.clear()
            return data.decode("utf-8", errors="replace")
        try:
            text = data.decode("utf-8")
            self._byte_buf.clear()
            return text
        except UnicodeDecodeError as exc:
            # Only the trailing bytes can be incomplete -- exc.start marks
            # where the truncated sequence begins; everything before it is a
            # complete, safe-to-emit prefix.
            text = data[: exc.start].decode("utf-8")
            self._byte_buf = list(data[exc.start :])
            return text
