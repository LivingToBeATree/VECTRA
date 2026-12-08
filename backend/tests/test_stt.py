from types import SimpleNamespace
from unittest.mock import MagicMock

from service.stt import STTService


def test_transcribe_returns_text_and_language():
    service = STTService()

    segment_1 = MagicMock()
    segment_1.text = "Hello"

    segment_2 = MagicMock()
    segment_2.text = "VECTRA"

    service.model = MagicMock()
    service.model.transcribe.return_value = (
        [segment_1, segment_2],
        SimpleNamespace(language="en"),
    )

    text, language = service.transcribe("sample.wav")

    assert text == "Hello VECTRA"
    assert language == "en"
    service.model.transcribe.assert_called_once_with(
        "sample.wav",
        beam_size=5,
        multilingual=True,
    )


def test_transcribe_fails_when_model_is_not_loaded():
    service = STTService()

    try:
        service.transcribe("sample.wav")
        assert False, "Expected RuntimeError"
    except RuntimeError as error:
        assert str(error) == "STT model has not been loaded"
