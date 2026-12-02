"""A minimal BERT scorer, so that predict.py does not have to import `transformers`.

Importing `transformers` takes several seconds (it loads code for text generation, compilation and more),
which is most of a predict.py run on a small input. At inference, a BertForSequenceClassification model is
only: embeddings -> N transformer layers -> pooler (tanh on [CLS]) -> one linear output. This file does
exactly that with plain PyTorch, using the same weights (model.safetensors) and the same tokenizer
(tokenizer.json, via the small `tokenizers` library). tests/test_bert_scorer.py checks that the outputs
match `transformers`.
"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer


def is_bert(folder: Path) -> bool:
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    return (cfg.get("model_type") == "bert" and cfg.get("hidden_act") == "gelu"
            and cfg.get("position_embedding_type", "absolute") == "absolute"
            and (folder / "tokenizer.json").exists())


class BertScorer:
    """BertForSequenceClassification with one output, inference only."""

    def __init__(self, folder: Path, device: str, dtype: torch.dtype, max_length: int):
        cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        self.heads = cfg["num_attention_heads"]
        self.layers = cfg["num_hidden_layers"]
        self.eps = cfg["layer_norm_eps"]
        self.w = {k: v.to(device=device, dtype=dtype)
                  for k, v in load_file(str(folder / "model.safetensors")).items()}

        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tok.enable_truncation(max_length)
        self.tok.enable_padding(pad_id=cfg.get("pad_token_id", 0))
        self.device = device

    def n_truncated(self, texts: list[str]) -> int:
        return sum(bool(e.overflowing) for e in self.tok.encode_batch(texts))

    def _linear(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return F.linear(x, self.w[name + ".weight"], self.w[name + ".bias"])

    def _norm(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return F.layer_norm(x, x.shape[-1:], self.w[name + ".weight"], self.w[name + ".bias"], self.eps)

    @torch.inference_mode()
    def __call__(self, texts: list[str]) -> list[float]:
        enc = self.tok.encode_batch(texts)
        ids = torch.tensor([e.ids for e in enc], device=self.device)
        keep = torch.tensor([e.attention_mask for e in enc], device=self.device, dtype=torch.bool)
        b, n = ids.shape

        e = "bert.embeddings."
        x = (self.w[e + "word_embeddings.weight"][ids]
             + self.w[e + "position_embeddings.weight"][:n]
             + self.w[e + "token_type_embeddings.weight"][0])   # single-segment input: type 0 everywhere
        x = self._norm(x, e + "LayerNorm")
        mask = keep[:, None, None, :]                            # every position may look at the real tokens only

        for i in range(self.layers):
            p = f"bert.encoder.layer.{i}."
            q, k, v = (self._linear(x, p + "attention.self." + m).view(b, n, self.heads, -1).transpose(1, 2)
                       for m in ("query", "key", "value"))
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(b, n, -1)
            x = self._norm(x + self._linear(a, p + "attention.output.dense"), p + "attention.output.LayerNorm")
            h = F.gelu(self._linear(x, p + "intermediate.dense"))          # exact (erf) GELU, as "gelu" in BERT
            x = self._norm(x + self._linear(h, p + "output.dense"), p + "output.LayerNorm")

        pooled = torch.tanh(self._linear(x[:, 0], "bert.pooler.dense"))   # the [CLS] token
        return self._linear(pooled, "classifier").squeeze(-1).float().clamp(0, 1).tolist()
