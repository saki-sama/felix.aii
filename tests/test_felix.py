import tempfile

import numpy as np

from felix import CharacterTokenizer, FelixConfig, FelixModel, FelixTrainer


def test_tokenizer_roundtrip() -> None:
    tok = CharacterTokenizer.from_text("abc")
    encoded = tok.encode("cba")
    decoded = tok.decode(encoded)
    assert decoded == "cba"


def test_model_forward_and_loss() -> None:
    tok = CharacterTokenizer.from_text("hello world")
    cfg = FelixConfig(vocab_size=tok.vocab_size)
    model = FelixModel(cfg)

    text_ids = tok.encode("hello world")
    x = np.array([text_ids[:-1]], dtype=np.int64)
    y = np.array([text_ids[1:]], dtype=np.int64)

    logits, loss = model.forward(x, y)
    assert logits.shape == (1, x.shape[1], tok.vocab_size)
    assert loss is not None
    assert loss > 0


def test_training_generation_and_serialization() -> None:
    tok = CharacterTokenizer.from_text("felix model")
    cfg = FelixConfig(vocab_size=tok.vocab_size)
    model = FelixModel(cfg)
    trainer = FelixTrainer(model)

    ids = tok.encode("felix model")
    x = np.array([ids[:-1]], dtype=np.int64)
    y = np.array([ids[1:]], dtype=np.int64)

    loss_before = trainer.train_step(x, y)
    assert loss_before > 0

    seed = np.array([tok.encode("fel")], dtype=np.int64)
    generated = model.generate(seed, max_new_tokens=5)
    assert generated.shape[1] == seed.shape[1] + 5

    with tempfile.NamedTemporaryFile(suffix=".json") as tmp:
        model.save(tmp.name)
        loaded = FelixModel.load(tmp.name)
        logits, _ = loaded.forward(x)
        assert logits.shape[-1] == tok.vocab_size
