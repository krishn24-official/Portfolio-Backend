from tokenizers import Tokenizer
from tokenizers.models import WordLevel


def test_tokenizers_still_has_the_methods_chroma_calls():
    """Chroma's embedding function calls these. tokenizers 1.0 removed them, which broke ingest.py."""
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.enable_truncation(max_length=256)
    tokenizer.enable_padding(pad_id=0, pad_token="[PAD]", length=256)
    assert len(tokenizer.encode("hello").ids) == 256
