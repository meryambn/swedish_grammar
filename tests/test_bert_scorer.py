"""bert_scorer.BertScorer must give the same tokens and scores as `transformers`."""

from pathlib import Path

import pytest
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BertConfig, BertTokenizerFast

from bert_scorer import BertScorer, is_bert

TEXTS = ["Vi måste vänta på bussen.", "Vi måste vänta för bussen.", "Hej!",
         "Under natten föll det nästan en halv meter snö, och på morgonen var vägarna helt oframkomliga."]
REAL_MODEL = Path("runs/nordic/e9kbbert_toy_s14/best")   # present after training E9 + toy; skipped otherwise


def transformers_scores(folder: Path, texts: list[str]) -> tuple[list, list]:
    tok = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForSequenceClassification.from_pretrained(folder).eval()
    enc = tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
    with torch.inference_mode():
        out = model(**enc).logits.squeeze(-1).clamp(0, 1).tolist()
    return enc["input_ids"].tolist(), out


def check(folder: Path, texts: list[str], tol: float) -> None:
    assert is_bert(folder)
    ids, expected = transformers_scores(folder, texts)
    scorer = BertScorer(folder, "cpu", torch.float32, 256)
    assert [e.ids for e in scorer.tok.encode_batch(texts)] == ids
    assert scorer(texts) == pytest.approx(expected, abs=tol)


def test_random_small_bert(tmp_path):
    torch.manual_seed(0)
    words = sorted({w for t in TEXTS for w in t.replace(",", " ,").replace(".", " .").replace("!", " !").split()})
    (tmp_path / "vocab.txt").write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words),
                                         encoding="utf-8")
    BertTokenizerFast(str(tmp_path / "vocab.txt"), do_lower_case=False).save_pretrained(tmp_path)
    cfg = BertConfig(vocab_size=5 + len(words), hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                     intermediate_size=64, num_labels=1)
    model = AutoModelForSequenceClassification.from_config(cfg)
    with torch.no_grad():   # random weights give outputs outside [0, 1]; shift them into range to compare
        model.classifier.bias.fill_(0.5)
        model.classifier.weight.mul_(0.1)
    model.save_pretrained(tmp_path)
    check(tmp_path, TEXTS, 1e-5)


@pytest.mark.skipif(not REAL_MODEL.exists(), reason="final model not trained locally")
def test_real_model():
    check(REAL_MODEL, TEXTS, 1e-4)
