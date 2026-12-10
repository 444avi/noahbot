import pytest

from bot import tokens


@pytest.fixture(autouse=True)
def _no_tokenizer_download():
    """Tests never download a Hugging Face tokenizer: use the char estimate."""
    tokens.configure("")
    yield
    tokens.configure("")
