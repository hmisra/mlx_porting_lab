import torch
import torch.nn as nn


class TinyTransformerTorch(nn.Module):
    def __init__(
        self, vocab_size=128, d_model=32, num_layers=2, num_heads=4, ff_dim=64, max_seq_len=64
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.num_layers = num_layers
        self.num_heads = num_heads

        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [TransformerBlockTorch(d_model, num_heads, ff_dim) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, x):
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h)
        h = self.norm(h)
        return self.head(h)


class TransformerBlockTorch(nn.Module):
    def __init__(self, d_model, num_heads, ff_dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, ff_dim), nn.GELU(), nn.Linear(ff_dim, d_model))

    def forward(self, x):
        # Causal mask for attention
        seq_len = x.size(1)
        mask = torch.triu(torch.ones(seq_len, seq_len) * float("-inf"), diagonal=1).to(x.device)

        nx = self.norm1(x)
        attn_out, _ = self.attn(nx, nx, nx, attn_mask=mask, is_causal=True)
        x = x + attn_out

        x = x + self.mlp(self.norm2(x))
        return x


def generate_deterministic_tiny_weights(seed=42) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    model = TinyTransformerTorch()
    return {k: v.clone() for k, v in model.state_dict().items()}
