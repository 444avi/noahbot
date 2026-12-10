import transformers

from bot import tokens


def test_falls_back_to_char_estimate_when_tokenizer_fails(monkeypatch):
    calls = []

    def boom(name, trust_remote_code=False):
        calls.append((name, trust_remote_code))
        raise OSError("no network")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", boom)
    tokens.configure("some/model")
    assert tokens.estimate("abcdefgh") == 2
    assert tokens.estimate("abcdefgh") == 2
    assert calls == [("some/model", False)]  # tried once, never retried


def test_uses_tokenizer_when_it_loads(monkeypatch):
    class Tok:
        def encode(self, text, add_special_tokens=False):
            return text.split()

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        lambda name, trust_remote_code=False: Tok())
    tokens.configure("some/model", trust_remote_code=True)
    assert tokens.tokenizer_loaded()
    assert tokens.estimate("one two three") == 3
    text, cut = tokens.truncate_to("w " * 100, 10)
    assert cut and tokens.estimate(text) <= 10
