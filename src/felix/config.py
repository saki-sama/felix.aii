from dataclasses import dataclass


@dataclass(slots=True)
class FelixConfig:
    """Configuration for the Felix language model."""

    vocab_size: int
    max_seq_len: int = 128
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 256
    dropout: float = 0.1
