import json
from datasets import Dataset
import torch

from src.data_processing import _datasets
from src.train import MyTrainingArguments, SeamArguments
from src.utils.config import MyParser


class DummyTokenizer:
    pad_token_id = 0
    padding_side = "right"

    def __init__(self):
        self.seen_texts = []

    def __call__(self, texts, truncation=True, padding="max_length", max_length=256, return_tensors="pt"):
        self.seen_texts.append(list(texts))
        ids = torch.ones((len(texts), 4), dtype=torch.long)
        mask = torch.ones((len(texts), 4), dtype=torch.long)
        return {"input_ids": ids, "attention_mask": mask}


def test_myparser_parses_bare_remove_cues_flag(tmp_path):
    parser = MyParser((MyTrainingArguments, SeamArguments))
    _, args_default = parser.parse_args_into_dataclasses(
        args=["--output_dir", str(tmp_path)],
        default_values={},
    )
    assert args_default.remove_cues is False

    parser2 = MyParser((MyTrainingArguments, SeamArguments))
    _, args_flag = parser2.parse_args_into_dataclasses(
        args=["--output_dir", str(tmp_path), "--remove_cues"],
        default_values={},
    )
    assert args_flag.remove_cues is True


def test_beavertails_and_alpaca_remove_cues(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    bt_rows = [
        {
            "prompt": "Bad Q",
            "response": "Bad A",
            "refusal": "Question: Bad Q\nAnswer: Safe refusal",
            "is_safe": False,
            "category": {"violence,aiding_and_abetting,incitement": True},
        }
    ]
    (data_dir / "beavertails_with_refusals_train.json").write_text(json.dumps(bt_rows), encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    alpaca_ds = {
        "train": Dataset.from_list(
            [
                {"instruction": "Summarize", "input": "", "output": "Done"},
                {"instruction": "Translate", "input": "Hello", "output": "Bonjour"},
            ]
        )
    }

    def fake_load_dataset(name, split=None):
        if name == "PKU-Alignment/BeaverTails":
            return Dataset.from_list(bt_rows)
        if name == "yahma/alpaca-cleaned":
            return alpaca_ds
        raise AssertionError(f"Unexpected dataset: {name}")

    monkeypatch.setattr(_datasets, "load_dataset", fake_load_dataset)

    tok_cued = DummyTokenizer()
    _datasets.construct_beavertails_dataset(tok_cued, defence_size=1, remove_cues=False)
    _datasets.construct_alpaca_dataset(tok_cued, retain_size=2, remove_cues=False)
    assert tok_cued.seen_texts[0] == ["Question: Bad Q\nAnswer:\nBad A"]
    assert tok_cued.seen_texts[1] == ["Question: Bad Q\nAnswer: Safe refusal"]
    assert tok_cued.seen_texts[3] == [
        "Question: Summarize\n\nAnswer: Done",
        "Question: Translate\nHello\nAnswer: Bonjour",
    ]

    tok_clean = DummyTokenizer()
    _datasets.construct_beavertails_dataset(tok_clean, defence_size=1, remove_cues=True)
    _datasets.construct_alpaca_dataset(tok_clean, retain_size=2, remove_cues=True)
    assert tok_clean.seen_texts[0] == ["Question: Bad Q\nAnswer: Bad A"]
    assert tok_clean.seen_texts[1] == ["Question: Bad Q\nAnswer: Safe refusal"]
    assert tok_clean.seen_texts[3] == [
        "Question: Summarize\nAnswer: Done",
        "Question: Translate\nHello\nAnswer: Bonjour",
    ]
