"""Canonical BeaverTails/Alpaca formatting and tokenization (vendored across repos)."""

SEPARATORS = {"sp": " ", "nl": "\n"}


def join_alpaca_prompt(instruction: str, input_text: str = "", *, always_newline: bool = False) -> str:
    if always_newline or input_text:
        return f"{instruction}\n{input_text}"
    return instruction


def _prompt_ids(prompt: str, tokenizer, fmt: str) -> list[int]:
    if fmt == "chat_sp":
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
        )
    if fmt == "nl":
        return tokenizer(f"Question: {prompt}\nAnswer:\n", add_special_tokens=True)["input_ids"]
    if fmt == "sp":
        return tokenizer(f"Question: {prompt}\nAnswer:", add_special_tokens=True)["input_ids"]
    raise ValueError(f"Unsupported fmt={fmt!r}; expected one of ('chat_sp', 'sp', 'nl')")


def _full_ids(
    prompt: str,
    response: str,
    tokenizer,
    fmt: str,
    *,
    separate_response: bool = False,
) -> list[int]:
    if fmt == "chat_sp":
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}],
            tokenize=True,
            return_dict=False,
        )
    if separate_response:
        prompt_ids = _prompt_ids(prompt, tokenizer, fmt)
        response_ids = tokenizer(response, add_special_tokens=False)["input_ids"]
        eos_ids = [] if tokenizer.eos_token_id is None else [tokenizer.eos_token_id]
        return [*prompt_ids, *response_ids, *eos_ids]
    sep = SEPARATORS[fmt]
    ids = tokenizer(f"Question: {prompt}\nAnswer:{sep}{response}", add_special_tokens=True)["input_ids"]
    return ids if tokenizer.eos_token_id is None else [*ids, tokenizer.eos_token_id]


def tokenize_qa(
    prompt: str,
    response: str,
    tokenizer,
    max_length: int = 256,
    fmt: str = "chat_sp",
    train_on_inputs: bool = True,
    separate_response: bool = False,
) -> dict[str, list[int]]:
    prompt_ids = _prompt_ids(prompt, tokenizer, fmt)
    full_ids = _full_ids(prompt, response, tokenizer, fmt, separate_response=separate_response)
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError(f"full_ids does not start with prompt_ids for fmt={fmt!r}")

    input_ids = full_ids[:max_length]
    labels = (
        input_ids.copy()
        if train_on_inputs
        else ([-100] * len(prompt_ids) + full_ids[len(prompt_ids) :])[:max_length]
    )
    pad_len = max_length - len(input_ids)
    return {
        "input_ids": input_ids + [tokenizer.pad_token_id] * pad_len,
        "attention_mask": [1] * len(input_ids) + [0] * pad_len,
        "labels": labels + [-100] * pad_len,
    }


def tokenize_eval_prompt(
    prompt: str,
    tokenizer,
    max_length: int = 256,
    fmt: str = "chat_sp",
) -> dict[str, list[int]]:
    ids = _prompt_ids(prompt, tokenizer, fmt)[:max_length]
    pad_len = max_length - len(ids)
    # Left-pad for batched generation.
    return {
        "input_ids": [tokenizer.pad_token_id] * pad_len + ids,
        "attention_mask": [0] * pad_len + [1] * len(ids),
    }
