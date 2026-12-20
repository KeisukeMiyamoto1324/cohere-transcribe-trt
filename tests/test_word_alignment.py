from types import SimpleNamespace

import pytest
from tokenizers import Regex, Tokenizer, decoders, models, normalizers
from transformers import PreTrainedTokenizerFast

from cohere.backend.word_alignment import make_targets, time_words


@pytest.mark.parametrize("language", ["ja", "zh", None])
def test_byte_characters_and_punctuation_keep_word_timestamps(language: str | None) -> None:
    vocab = {token: index for index, token in enumerate(("「", "」", "、", "。", "く", "選", *(f"<0x{i:02X}>" for i in range(256))))}
    text_backend = Tokenizer(models.BPE(vocab, [], byte_fallback=True))
    text_backend.decoder = decoders.ByteFallback()

    alignment_vocab = {char: index for index, char in enumerate("▁敷く選択肢")}
    alignment_backend = Tokenizer(models.BPE(alignment_vocab, []))
    alignment_backend.normalizer = normalizers.Replace(Regex(r"[\p{P}\s�]"), "")
    proc = SimpleNamespace(
        tokenizer=PreTrainedTokenizerFast(tokenizer_object=text_backend),
        alignment_tokenizer=PreTrainedTokenizerFast(tokenizer_object=alignment_backend),
        feature_extractor=SimpleNamespace(hop_length=160, sampling_rate=16000),
        word_start_token="▁",
    )

    text = "「敷く」、選択肢。"
    [target] = make_targets(proc, [text], [language])
    spans = [(index * 2, index * 2 + 1) for index in range(len(target.ids))]
    timed, error = time_words(proc, target.words, spans, [12], None)

    assert target.words == [("「敷", [1]), ("く」、", [2]), ("選", [3]), ("択", [4]), ("肢。", [5])]
    assert timed == [("「敷", 0.0, 0.01), ("く」、", 0.02, 0.03), ("選", 0.04, 0.05), ("択", 0.06, 0.07), ("肢。", 0.08, 0.09)]
    assert error is None
