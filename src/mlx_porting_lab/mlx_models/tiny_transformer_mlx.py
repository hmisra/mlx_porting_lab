try:
    import mlx.core as mx  # noqa: F401
    import mlx.nn as nn
except ImportError as e:
    raise ImportError(
        "mlx failed to import ("
        + str(e)
        + "). On Linux install 'mlx[cpu]' (provides libmlx.so); on Apple Silicon plain 'mlx' is correct."
    ) from e


class TransformerBlockMLX(nn.Module):
    def __init__(self, d_model: int, num_heads: int, ff_dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiHeadAttention(d_model, num_heads, bias=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, ff_dim), nn.GELU(), nn.Linear(ff_dim, d_model))

    def __call__(self, x, mask=None):
        nx = self.norm1(x)
        attn_out = self.attn(nx, nx, nx, mask)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class TinyTransformerMLX(nn.Module):
    def __init__(
        self, vocab_size=128, d_model=32, num_layers=2, num_heads=4, ff_dim=64, max_seq_len=64
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model

        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = [TransformerBlockMLX(d_model, num_heads, ff_dim) for _ in range(num_layers)]
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def __call__(self, x):
        h = self.embed(x)

        # Causal mask
        B, L = x.shape
        mask = nn.MultiHeadAttention.create_additive_causal_mask(L, h.dtype)

        for layer in self.layers:
            h = layer(h, mask)
        h = self.norm(h)
        return self.head(h)
