"""Tokenizer-native structural eligibility for exact REDACT re-picks.

The LLaDA tokenizer is byte-level BPE.  Decoding an isolated vocabulary item
with replacement errors is therefore not enough to decide whether it is a bad
token: a perfectly valid UTF-8 code point may span several vocabulary items.
This module works on the tokenizer's underlying bytes instead.

``byte_special`` prevents REDACT from introducing an unexpected special token,
a literal U+FFFD, or a byte fragment when the base top-1 is a complete UTF-8
piece.  If the base top-1 is itself a fragment, only candidates with the same
UTF-8 state transition are eligible.

``same_class`` additionally requires the candidate to preserve the base
top-1's exact UTF-8 state transition, broad token class, whitespace boundary,
and ASCII bracket signature.  The base top-1 is always eligible, so an empty
shortlist can never be created.  Tokenizer-native stop tokens remain eligible
as an early, structurally valid termination; once the base top-1 is a stop
token, ordinary tokens cannot override it.
"""

from __future__ import annotations

from dataclasses import dataclass
import unicodedata
from typing import Iterable


VALID_STRUCTURAL_GUARD_MODES = frozenset({"none", "byte_special", "same_class"})

_ACCEPT = 0
_INVALID = -1

# UTF-8 validator states.  A state is (continuations remaining, range for the
# next byte).  The restricted E0/ED/F0/F4 states enforce overlong, surrogate,
# and >U+10FFFF exclusions, not merely the superficial 10xxxxxx pattern.
_UTF8_STATES: tuple[tuple[int, int, int], ...] = (
    (0, 0x00, 0x7F),
    (1, 0x80, 0xBF),
    (2, 0x80, 0xBF),
    (2, 0xA0, 0xBF),
    (2, 0x80, 0x9F),
    (3, 0x80, 0xBF),
    (3, 0x90, 0xBF),
    (3, 0x80, 0x8F),
)
_STATE_TO_INDEX = {state: index for index, state in enumerate(_UTF8_STATES)}
_BRACKETS = frozenset("()[]{}")
_MARKUP = frozenset("*#`_~<>|^={}[]()\\/")


def resolve_tokenizer_special_ids(tokenizer) -> tuple[int, ...]:
    """Return every tokenizer-added special id, not only named role tokens.

    ``PreTrainedTokenizerBase.all_special_ids`` omits unnamed reserved tokens
    even when their ``AddedToken.special`` bit is true (LLaDA has 269 added
    specials but only nine named specials).  Candidate legality and provenance
    need the complete set.
    """
    values = {
        int(token_id)
        for token_id in (getattr(tokenizer, "all_special_ids", []) or [])
        if token_id is not None and int(token_id) >= 0
    }
    for token_id, added_token in (
        getattr(tokenizer, "added_tokens_decoder", {}) or {}
    ).items():
        if bool(getattr(added_token, "special", False)):
            values.add(int(token_id))
    return tuple(sorted(values))


def _byte_to_unicode() -> dict[int, str]:
    """Return the reversible alphabet used by GPT-2/ByteLevel BPE."""
    byte_values = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    codepoints = list(byte_values)
    extra = 0
    for value in range(256):
        if value not in byte_values:
            byte_values.append(value)
            codepoints.append(256 + extra)
            extra += 1
    return dict(zip(byte_values, (chr(value) for value in codepoints)))


_BYTE_LEVEL_INVERSE = {char: value for value, char in _byte_to_unicode().items()}


def bytes_to_byte_level_token(value: bytes) -> str:
    """Encode raw bytes into a ByteLevel vocabulary string (mainly for tests)."""
    forward = _byte_to_unicode()
    return "".join(forward[byte] for byte in value)


def _raw_token_bytes(token: str) -> bytes | None:
    try:
        return bytes(_BYTE_LEVEL_INVERSE[char] for char in token)
    except KeyError:
        # Added tokens need not use the ByteLevel alphabet.  They are handled
        # through tokenizer special-token metadata rather than guessed here.
        return None


def _advance_utf8(state_index: int, byte: int) -> int:
    if state_index == _INVALID:
        return _INVALID
    remaining, lower, upper = _UTF8_STATES[state_index]
    if remaining:
        if not lower <= byte <= upper:
            return _INVALID
        if remaining == 1:
            return _ACCEPT
        return _STATE_TO_INDEX[(remaining - 1, 0x80, 0xBF)]

    if byte <= 0x7F:
        return _ACCEPT
    if 0xC2 <= byte <= 0xDF:
        return _STATE_TO_INDEX[(1, 0x80, 0xBF)]
    if byte == 0xE0:
        return _STATE_TO_INDEX[(2, 0xA0, 0xBF)]
    if 0xE1 <= byte <= 0xEC or 0xEE <= byte <= 0xEF:
        return _STATE_TO_INDEX[(2, 0x80, 0xBF)]
    if byte == 0xED:
        return _STATE_TO_INDEX[(2, 0x80, 0x9F)]
    if byte == 0xF0:
        return _STATE_TO_INDEX[(3, 0x90, 0xBF)]
    if 0xF1 <= byte <= 0xF3:
        return _STATE_TO_INDEX[(3, 0x80, 0xBF)]
    if byte == 0xF4:
        return _STATE_TO_INDEX[(3, 0x80, 0x8F)]
    return _INVALID


def utf8_transition_signature(value: bytes) -> tuple[int, ...]:
    """Exact finite-state UTF-8 transition induced by ``value``."""
    outcomes: list[int] = []
    for initial_state in range(len(_UTF8_STATES)):
        state = initial_state
        for byte in value:
            state = _advance_utf8(state, byte)
            if state == _INVALID:
                break
        outcomes.append(state)
    return tuple(outcomes)


def _token_class(text: str | None) -> str:
    if text is None:
        return "byte_fragment"
    if text and text.isspace():
        return "whitespace"
    stripped = text.strip()
    if stripped and all(char in _MARKUP for char in stripped):
        return "markup"
    if stripped and all(
        unicodedata.category(char).startswith("P") for char in stripped
    ):
        return "punctuation"
    if stripped and all(
        unicodedata.category(char).startswith("S") for char in stripped
    ):
        return "symbol"
    if any(unicodedata.category(char)[0] in {"L", "N"} for char in stripped):
        return "lexical"
    return "other"


@dataclass(frozen=True)
class TokenStructuralProfile:
    utf8_transition: tuple[int, ...]
    standalone_utf8: bool
    literal_replacement: bool
    token_class: str
    whitespace_boundary: tuple[bool, bool, bool, bool]
    bracket_signature: str


def _profile(raw_bytes: bytes) -> TokenStructuralProfile:
    transition = utf8_transition_signature(raw_bytes)
    standalone = transition[_ACCEPT] == _ACCEPT
    text = raw_bytes.decode("utf-8") if standalone else None
    whitespace = (
        bool(text and text[:1].isspace()),
        bool(text and text[-1:].isspace()),
        bool(text and text.isspace()),
        bool(text and ("\n" in text or "\r" in text)),
    )
    return TokenStructuralProfile(
        utf8_transition=transition,
        standalone_utf8=standalone,
        literal_replacement=bool(text and "\ufffd" in text),
        token_class=_token_class(text),
        whitespace_boundary=whitespace,
        bracket_signature="".join(char for char in (text or "") if char in _BRACKETS),
    )


@dataclass(frozen=True)
class TokenStructuralGuard:
    mode: str
    profiles: tuple[TokenStructuralProfile | None, ...]
    unexpected_special_ids: frozenset[int]
    stop_token_ids: frozenset[int]

    def byte_boundary_violation_count(self, token_ids: Iterable[int]) -> int:
        """Validate the concatenated ByteLevel stream across token boundaries."""
        state = _ACCEPT
        violations = 0
        for raw_token_id in token_ids:
            token_id = int(raw_token_id)
            if token_id in self.stop_token_ids:
                break
            if token_id in self.unexpected_special_ids:
                # Special-token presence is reported independently.  Reset the
                # byte automaton so it cannot manufacture a cross-special pair.
                state = _ACCEPT
                continue
            profile = self._profile_for_id(token_id)
            if profile is None:
                violations += 1
                state = _ACCEPT
                continue
            next_state = profile.utf8_transition[state]
            if next_state == _INVALID:
                violations += 1
                # Recover locally so one bad boundary does not count every
                # subsequent ASCII token as another violation.
                next_state = profile.utf8_transition[_ACCEPT]
                state = _ACCEPT if next_state == _INVALID else next_state
            else:
                state = next_state
        if state != _ACCEPT:
            violations += 1
        return violations

    def candidate_eligibility(
        self,
        base_token_id: int,
        candidate_token_ids: Iterable[int],
    ) -> list[bool]:
        """Return shortlist-aligned eligibility without ever removing base top-1."""
        base_token_id = int(base_token_id)
        base_is_stop = base_token_id in self.stop_token_ids
        base_profile = self._profile_for_id(base_token_id)
        eligible: list[bool] = []
        for raw_candidate in candidate_token_ids:
            candidate = int(raw_candidate)
            if candidate == base_token_id:
                eligible.append(True)
                continue
            if candidate in self.stop_token_ids:
                eligible.append(True)
                continue
            if base_is_stop or candidate in self.unexpected_special_ids:
                eligible.append(False)
                continue
            candidate_profile = self._profile_for_id(candidate)
            if candidate_profile is None or candidate_profile.literal_replacement:
                eligible.append(False)
                continue
            if base_profile is None or base_profile.literal_replacement:
                # Unknown/special/literal-U+FFFD base pieces are preserved, not
                # used as permission for a different structural token.
                eligible.append(False)
                continue
            if self.mode == "byte_special":
                if base_profile.standalone_utf8:
                    eligible.append(candidate_profile.standalone_utf8)
                else:
                    eligible.append(
                        candidate_profile.utf8_transition
                        == base_profile.utf8_transition
                    )
                continue
            if self.mode == "same_class":
                eligible.append(
                    candidate_profile.utf8_transition
                    == base_profile.utf8_transition
                    and candidate_profile.token_class == base_profile.token_class
                    and candidate_profile.whitespace_boundary
                    == base_profile.whitespace_boundary
                    and candidate_profile.bracket_signature
                    == base_profile.bracket_signature
                )
                continue
            raise ValueError(f"unsupported structural guard mode: {self.mode!r}")
        return eligible

    def _profile_for_id(self, token_id: int) -> TokenStructuralProfile | None:
        if token_id < 0 or token_id >= len(self.profiles):
            return None
        return self.profiles[token_id]


def build_token_structural_guard(
    tokenizer,
    mode: str,
    *,
    stop_token_ids: Iterable[int] = (),
) -> TokenStructuralGuard | None:
    """Build immutable ByteLevel profiles once per evaluation run."""
    mode = str(mode).lower()
    if mode not in VALID_STRUCTURAL_GUARD_MODES:
        raise ValueError(
            "structural guard mode must be one of "
            f"{sorted(VALID_STRUCTURAL_GUARD_MODES)}; got {mode!r}."
        )
    if mode == "none":
        return None

    backend = getattr(tokenizer, "backend_tokenizer", None)
    decoder = getattr(backend, "decoder", None)
    if "bytelevel" not in type(decoder).__name__.lower() and "bytelevel" not in str(
        decoder
    ).lower():
        raise TypeError(
            f"structural guard {mode!r} requires a ByteLevel tokenizer decoder; "
            f"got {type(decoder).__name__}."
        )

    vocab = tokenizer.get_vocab()
    vocab_size = int(len(tokenizer))
    id_to_token: list[str | None] = [None] * vocab_size
    for token, token_id in vocab.items():
        token_id = int(token_id)
        if 0 <= token_id < vocab_size:
            id_to_token[token_id] = str(token)

    profiles: list[TokenStructuralProfile | None] = []
    for token in id_to_token:
        raw_bytes = None if token is None else _raw_token_bytes(token)
        profiles.append(None if raw_bytes is None else _profile(raw_bytes))

    stops = frozenset(int(token_id) for token_id in stop_token_ids)
    specials = frozenset(resolve_tokenizer_special_ids(tokenizer))
    return TokenStructuralGuard(
        mode=mode,
        profiles=tuple(profiles),
        unexpected_special_ids=specials - stops,
        stop_token_ids=stops,
    )
