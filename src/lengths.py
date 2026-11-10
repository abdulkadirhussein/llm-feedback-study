"""Token counting with the generator model's own tokenizer (used to length-match condition C to B).
Needs:  pip install transformers   (first call downloads the tokenizer files only, ~10 MB,
not the model weights; after that it is cached)."""
TOKENIZER_NAME = "Qwen/Qwen2.5-Coder-7B-Instruct"  # same family as the Ollama model in llm.py

_tokenizer = None


def count_tokens(text):
    global _tokenizer
    if _tokenizer is None:
        try:
            from transformers import AutoTokenizer
        except ImportError:
            raise SystemExit("Install the tokenizer library first:  pip install transformers")
        _tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    return len(_tokenizer.encode(text, add_special_tokens=False))
