
import re


SENTENCE_BOUNDARY = re.compile(
    r"(?<=[.!?;])\s+|\n+"
)


def encode_text(text, tokenizer):

    return tokenizer(
        text,
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
        verbose=False,
    )


def split_text_windows(
    text,
    tokenizer,
    window_size=180,
    overlap=48,
    max_windows=128,
):

    if window_size < 1:
        raise ValueError("Invalid window size")

    if not 0 <= overlap < window_size:
        raise ValueError("Invalid overlap")

    if max_windows < 1:
        raise ValueError("Invalid window limit")

    if not text or not text.strip():
        return []

    encoded = encode_text(text, tokenizer)

    token_ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]

    if not token_ids:
        return []

    if len(token_ids) <= window_size:

        return [{
            "text": text,
            "token_start": 0,
            "token_end": len(token_ids),
            "kind": "complete",
        }]

    windows = []
    seen = set()

    def add_window(
        segment,
        token_start,
        token_end,
        kind,
    ):

        segment = segment.strip()

        if not segment or segment in seen:
            return

        if len(windows) >= max_windows:

            raise ValueError(
                "Message exceeds supported "
                "window count"
            )

        seen.add(segment)

        windows.append({
            "text": segment,
            "token_start": token_start,
            "token_end": token_end,
            "kind": kind,
        })

    # Stage 1:
    # Sentence-aware local analysis.

    boundaries = [0]

    boundaries.extend(
        match.end()
        for match in
        SENTENCE_BOUNDARY.finditer(text)
    )

    boundaries.append(len(text))

    for char_start, char_end in zip(
        boundaries,
        boundaries[1:],
    ):

        segment = text[char_start:char_end]

        if not segment.strip():
            continue

        indices = [

            index

            for index, (left, right)
            in enumerate(offsets)

            if right > char_start
            and left < char_end
            and right > left
        ]

        if not indices:
            continue

        if len(indices) <= window_size:

            add_window(
                segment,
                indices[0],
                indices[-1] + 1,
                "sentence",
            )

    # Stage 2:
    # Retain overlapping context windows.

    stride = window_size - overlap

    for start in range(
        0,
        len(token_ids),
        stride,
    ):

        end = min(
            start + window_size,
            len(token_ids),
        )

        char_start = (
            0
            if start == 0
            else offsets[start][0]
        )

        char_end = (
            len(text)
            if end == len(token_ids)
            else offsets[end - 1][1]
        )

        add_window(
            text[char_start:char_end],
            start,
            end,
            "context",
        )

        if end == len(token_ids):
            break

    return windows
