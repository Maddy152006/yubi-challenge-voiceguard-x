
def split_text_windows(
    text,
    tokenizer,
    window_size=180,
    overlap=48,
    max_windows=128,
):

    if window_size < 1:
        raise ValueError(
            "Window size must be positive"
        )

    if not 0 <= overlap < window_size:
        raise ValueError(
            "Invalid window overlap"
        )

    if max_windows < 1:
        raise ValueError(
            "Invalid maximum window count"
        )

    if not text or not text.strip():
        return []

    encoded = tokenizer(

        text,

        add_special_tokens=False,

        truncation=False,

        return_offsets_mapping=True,
    )

    token_ids = encoded["input_ids"]

    offsets = encoded["offset_mapping"]

    if not token_ids:
        return []

    if len(token_ids) <= window_size:

        return [{

            "text": text,

            "token_start": 0,

            "token_end": len(token_ids),
        }]

    windows = []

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

        windows.append({

            "text": text[
                char_start:char_end
            ],

            "token_start": start,

            "token_end": end,
        })

        if len(windows) > max_windows:

            raise ValueError(

                "Message exceeds maximum "
                "supported window count"
            )

        if end == len(token_ids):
            break

    return windows
