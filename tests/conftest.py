import pytest
import torch
from torch import nn

VOCAB = 64
MASK_ID = 62
EOS_ID = 63


class TinyBlockModel(nn.Module):
    """Random one-layer transformer with the LLaDA call signature: model(x, mask4d, position_ids) -> logits."""

    def __init__(self, vocab: int = VOCAB, dim: int = 32, max_len: int = 512, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.tok = nn.Embedding(vocab, dim)
        self.pos = nn.Embedding(max_len, dim)
        self.attn = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.head = nn.Linear(dim, vocab)
        self.eval()

    def forward(self, x, attention_mask, position_ids):
        h = self.tok(x) + self.pos(position_ids)
        blocked = attention_mask[0, 0] == 0  # True = may not attend
        h = h + self.attn(h, h, h, attn_mask=blocked, need_weights=False)[0]
        logits = 3.0 * self.head(h)
        logits[..., MASK_ID] = -1e4  # never propose the mask token
        return logits


@pytest.fixture
def tiny_model():
    return TinyBlockModel()


@pytest.fixture
def prompt():
    return torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
