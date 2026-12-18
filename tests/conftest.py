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
        """Sampler-level call: attention_mask holds 1 (attend) / 0 (blocked)."""
        additive = torch.zeros_like(attention_mask[0, 0]).masked_fill(attention_mask[0, 0] == 0, float("-inf"))
        return self.logits(x, additive, position_ids)

    def rows(self, x, attention_mask, position_ids, rows):
        """Batched sampler-level call (`BatchModelFn`): logits at `rows` only; mask 1 attend, 0 or -1 blocked."""
        additive = torch.zeros(attention_mask.shape).masked_fill(attention_mask != 1, float("-inf"))
        h = self.hidden(x, additive, position_ids)
        return self.head_logits(h.gather(1, rows[..., None].expand(-1, -1, h.shape[-1])))

    def hidden(self, x, additive_mask, position_ids):
        """Like real attention, the mask ((L, L) or per sequence (B, 1, L, L)) is added to the scores."""
        if additive_mask.ndim == 4:
            additive_mask = additive_mask[:, 0].repeat_interleave(self.attn.num_heads, dim=0)
        h = self.tok(x) + self.pos(position_ids)
        return h + self.attn(h, h, h, attn_mask=additive_mask, need_weights=False)[0]

    def head_logits(self, h):
        logits = 3.0 * self.head(h)
        logits[..., MASK_ID] = -1e4  # never propose the mask token
        return logits

    def logits(self, x, additive_mask, position_ids):
        return self.head_logits(self.hidden(x, additive_mask, position_ids))


@pytest.fixture
def tiny_model():
    return TinyBlockModel()


@pytest.fixture
def prompt():
    return torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
