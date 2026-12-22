"""Translates between Bengali and English with BanglaT5."""

from __future__ import annotations

from .models import TRANSLATION_MODELS, ModelProblem
from .sentences import bengali_full_stop, split_sentences


class Translator:
    """BanglaT5 run with CTranslate2. Loads both directions once and keeps them in memory."""

    SPECIAL = {"</s>", "<pad>", "<unk>"}

    def __init__(self, device: str = "cpu", threads: int = 0) -> None:
        import ctranslate2
        import sentencepiece
        from normalizer import normalize

        self._normalize = normalize
        self.models, self.tokenizers = {}, {}
        for source, path in TRANSLATION_MODELS.items():
            if not (path / "model.bin").exists() or not (path / "spiece.model").exists():
                raise ModelProblem(f"Translation model missing: {path}\n"
                                   "Run: uv run python scripts/prepare_models.py convert-translation")
            self.models[source] = ctranslate2.Translator(str(path), device=device, compute_type="int8",
                                                         intra_threads=threads)
            self.tokenizers[source] = sentencepiece.SentencePieceProcessor(model_file=str(path / "spiece.model"))

    def translate_sentences(self, sentences: list[str], source: str) -> list[str]:
        """Translate each sentence into the other language: "bn" -> English, "en" -> Bengali."""
        if not sentences:
            return []
        tokenizer = self.tokenizers[source]
        batch = [tokenizer.encode(self._normalize(s), out_type=str) + ["</s>"] for s in sentences]
        # Generation settings from the models' own config.json: 4 beams, length penalty 0.6.
        results = self.models[source].translate_batch(
            batch, beam_size=4, length_penalty=0.6, max_input_length=512, max_decoding_length=256,
        )
        out = []
        for result in results:
            pieces = [t for t in result.hypotheses[0] if t not in self.SPECIAL]
            sentence = tokenizer.decode_pieces(pieces).strip()
            out.append(bengali_full_stop(sentence) if source == "en" else sentence)
        return out

    def translate(self, text: str, source: str) -> str:
        return " ".join(self.translate_sentences(split_sentences(text), source))
