from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from service.llm import AssistantResponse, LLMService


@patch("service.llm.genai.Client")
def test_generate_answer_uses_structured_output(mock_client):
    client = MagicMock()
    parsed = AssistantResponse(
        confidence="confident",
        text_answer="Library answer.",
        text_tts="Library answer.",
    )
    client.models.generate_content.return_value.parsed = parsed
    mock_client.return_value = client

    with patch(
        "service.llm.settings",
        SimpleNamespace(
            GEMINI_API_KEY="test-key",
            GEMINI_MODEL="configured-gemini-model",
        ),
    ):
        service = LLMService()
        answer = service.generate_answer("Question?", "Library context.")

    assert answer == parsed

    call = client.models.generate_content.call_args
    assert call.kwargs["model"] == "configured-gemini-model"

    config = call.kwargs["config"]
    assert config.temperature == 0.0
    assert config.response_mime_type == "application/json"
    assert config.response_schema is AssistantResponse


@patch("service.llm.genai.Client")
def test_generate_answer_rejects_invalid_response(mock_client):
    client = MagicMock()
    client.models.generate_content.return_value.parsed = None
    mock_client.return_value = client

    with patch(
        "service.llm.settings",
        SimpleNamespace(
            GEMINI_API_KEY="test-key",
            GEMINI_MODEL="configured-gemini-model",
        ),
    ):
        service = LLMService()

        with pytest.raises(
            RuntimeError,
            match="invalid structured response",
        ):
            service.generate_answer(
                "Where is the library?",
                "The library is on the first floor.",
            )
