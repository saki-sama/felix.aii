# Felix (Open-Source AI Model)

Felix is a lightweight, open-source language model baseline implemented in pure Python + NumPy.
It includes the core pieces to train, run, and ship a compact model:

- Configurable model config (`FelixConfig`)
- Character-level tokenizer (`CharacterTokenizer`)
- Training utility (`FelixTrainer`)
- Text generation (`generate`)
- Save/load methods for model persistence

## Install

```bash
pip install -e .
```

## Quick Start

```python
import numpy as np
from felix import CharacterTokenizer, FelixConfig, FelixModel, FelixTrainer

text = "hello felix model"
tok = CharacterTokenizer.from_text(text)
ids = tok.encode(text)

config = FelixConfig(vocab_size=tok.vocab_size)
model = FelixModel(config)
trainer = FelixTrainer(model, lr=0.1)

x = np.array([ids[:-1]], dtype=np.int64)
y = np.array([ids[1:]], dtype=np.int64)

loss = trainer.train_step(x, y)
print("loss:", loss)

seed = np.array([tok.encode("hel")], dtype=np.int64)
out = model.generate(seed, max_new_tokens=10)
print(tok.decode(out[0].tolist()))
```

## Note

This project is meant as a transparent educational implementation of an open-source model named **Felix** with complete core functions.
