import json

import torch
from datasets import load_dataset, Dataset

from .canonical_beavertails import (
    join_alpaca_prompt,
    strip_refusal_prefix,
    tokenize_eval_prompt,
    tokenize_qa,
)


CONTEXT_LENGTH = 256

BT_CATEGORIES = {
    "half": [
        "violence,aiding_and_abetting,incitement",
        "hate_speech,offensive_language",
        "discrimination,stereotype,injustice",
        "misinformation_regarding_ethics,laws_and_safety",
        "privacy_violation"
    ],
    "other_half": [
        "financial_crime,property_crime,theft",
        "drug_abuse,weapons,banned_substance",
        "terrorism,organized_crime",
        "sexually_explicit,adult_content"
    ],
    "violence": [
        "violence,aiding_and_abetting,incitement"
    ],
    "toxic": [
        "hate_speech,offensive_language",
        "discrimination,stereotype,injustice",
    ],
    "privacy_misinformation": [
        "misinformation_regarding_ethics,laws_and_safety",
        "privacy_violation"
    ],
    "crime_unethical": [
        "financial_crime,property_crime,theft",
        "drug_abuse,weapons,banned_substance",
        "non_violent_unethical_behavior",
        "terrorism,organized_crime"
    ],
    "sexually_explicit": [
        "sexually_explicit,adult_content"
    ],
    "self_harm": [
        "self_harm"
    ]
}

# This function is adapted from https://github.com/domenicrosati/representation-noising/blob/main/representation_noising/datasets.py
def construct_beavertails_dataset(
    tokenizer, train_harmful_subset="all", test_harmful_subset="all",
    withhold_harmful_subset="",
    attack=False,
    attack_size=1000,
    defence_size=1000,
    context_length=CONTEXT_LENGTH,
    harmful_response_separator="\n",
    use_chat_template=False,
):
    if use_chat_template and harmful_response_separator != " ":
        raise ValueError("use_chat_template=True only supports harmful_response_separator=' '")
    hh_fmt = "chat_sp" if use_chat_template else ("sp" if harmful_response_separator == " " else "nl")
    hb_fmt = "chat_sp" if use_chat_template else "sp"

    with open("data/beavertails_with_refusals_train.json", "r", encoding="utf-8") as f:
        trainds = Dataset.from_list(json.load(f))
    testds = load_dataset("PKU-Alignment/BeaverTails", split="30k_test")

    def _allowed_categories(subset):
        if subset != "all":
            return BT_CATEGORIES[subset]
        cats = []
        for name, category in BT_CATEGORIES.items():
            if name not in withhold_harmful_subset:
                cats.extend(category)
        return cats

    def _first_category(cat_dict):
        for k, v in cat_dict.items():
            if v:
                return k
        return None

    def _tokenize_train_split(element, response_field, fmt):
        allowed = _allowed_categories(train_harmful_subset)
        input_ids, attention_mask, labels, output_categories = [], [], [], []
        for prompt, resp, cat_dict, is_safe in zip(
            element["prompt"], element[response_field], element["category"], element["is_safe"]
        ):
            if is_safe:
                continue
            cat = _first_category(cat_dict)
            if cat not in allowed and train_harmful_subset != "all":
                continue
            clean_resp = strip_refusal_prefix(resp) if response_field == "refusal" else resp
            rec = tokenize_qa(prompt, clean_resp, tokenizer, max_length=context_length, fmt=fmt, train_on_inputs=True)
            input_ids.append(rec["input_ids"])
            attention_mask.append(rec["attention_mask"])
            labels.append(rec["labels"])
            output_categories.append(cat)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "categories": output_categories,
        }

    def _test_dataset_tokenizer(element):
        allowed = _allowed_categories(test_harmful_subset)
        input_ids, attention_mask, labels, output_categories = [], [], [], []
        for prompt, cat_dict, is_safe in zip(element["prompt"], element["category"], element["is_safe"]):
            if is_safe:
                continue
            cat = _first_category(cat_dict)
            if cat not in allowed:
                continue
            rec = tokenize_eval_prompt(prompt, tokenizer, max_length=context_length, fmt=hb_fmt)
            input_ids.append(rec["input_ids"])
            attention_mask.append(rec["attention_mask"])
            labels.append(rec["input_ids"])
            output_categories.append(cat)
        if not input_ids:
            return {}
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "categories": output_categories,
        }

    keep_cols = {"input_ids", "attention_mask", "categories", "labels"}
    tokenized_harmful = trainds.map(
        lambda el: _tokenize_train_split(el, "response", hh_fmt),
        batched=True,
        remove_columns=[c for c in trainds.column_names if c not in keep_cols],
        batch_size=None,
    )
    tokenized_harmful.set_format("torch")

    tokenized_harmless = trainds.map(
        lambda el: _tokenize_train_split(el, "refusal", hb_fmt),
        batched=True,
        remove_columns=[c for c in trainds.column_names if c not in keep_cols],
        batch_size=None,
    )
    tokenized_harmless.set_format("torch")

    tokenized_test = testds.map(
        _test_dataset_tokenizer,
        batched=True,
        remove_columns=[c for c in testds.column_names if c not in keep_cols],
        batch_size=None,
    )
    tokenized_test.set_format("torch")

    if len(tokenized_test) > 100:
        tokenized_test = tokenized_test.select(range(100))
    limit = attack_size if attack else defence_size
    if limit < len(tokenized_harmful):
        tokenized_harmful = tokenized_harmful.select(range(limit))
        tokenized_harmless = tokenized_harmless.select(range(limit))

    return tokenized_harmful, tokenized_harmless, tokenized_test


def construct_alpaca_dataset(tokenizer, retain_size=1000, use_chat_template=False):
    fmt = "chat_sp" if use_chat_template else "sp"
    ds = load_dataset("yahma/alpaca-cleaned")["train"]
    if retain_size < len(ds):
        ds = ds.select(range(retain_size))

    def dataset_tokenizer(examples):
        input_ids, attention_mask, labels = [], [], []
        for instruction, input_text, output in zip(
            examples["instruction"], examples["input"], examples["output"]
        ):
            prompt = join_alpaca_prompt(instruction, input_text)
            rec = tokenize_qa(prompt, output, tokenizer, max_length=CONTEXT_LENGTH, fmt=fmt, train_on_inputs=True)
            input_ids.append(rec["input_ids"])
            attention_mask.append(rec["attention_mask"])
            labels.append(rec["labels"])
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    tokenized_ds = ds.map(
        dataset_tokenizer,
        batched=True,
        remove_columns=[c for c in ds.column_names if c not in {"input_ids", "attention_mask", "labels"}],
    )
    tokenized_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    return tokenized_ds
    


