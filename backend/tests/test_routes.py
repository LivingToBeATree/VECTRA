import base64
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from common.config import settings
from service.llm import AssistantResponse
from service.main import app


@contextmanager
def _patched_pipeline(
    retriever: MagicMock | None = None,
    llm: MagicMock | None = None,
    synthesize=None,
):
    retriever = retriever or MagicMock()
    llm = llm or MagicMock()
    synthesize = synthesize or (lambda _text: (b"fake-wav-data", 1.0))

    with (
        patch("service.main.stt_service") as mock_stt,
        patch("service.main.tts_service") as mock_tts,
        patch("service.main.RetrieverService") as mock_retriever_class,
        patch("service.main.LLMService") as mock_llm_class,
    ):
        mock_tts.synthesize.side_effect = synthesize
        mock_retriever_class.return_value = retriever
        mock_llm_class.return_value = llm
        yield mock_stt, mock_tts


def test_answer_returns_structured_payload():
    fake_retriever = MagicMock()
    fake_retriever.search.return_value = [
        {
            "document": "Where is the podcast room?",
            "metadata": {"answer": "The podcast room is on Floor 1."},
            "distance": 0.2,
        }
    ]

    fake_llm = MagicMock()
    fake_llm.generate_answer.return_value = AssistantResponse(
        confidence="confident",
        text_answer="The podcast room is on Floor 1.",
        text_tts="The podcast room is on floor one.",
    )

    with _patched_pipeline(
        fake_retriever,
        fake_llm,
        lambda _text: (b"fake-wav-data", 1.25),
    ):
        with TestClient(app) as client:
            response = client.post(
                "/api/answer",
                json={"question": "Where is the podcast room?"},
            )

    assert response.status_code == 200
    data = response.json()
    assert data["confidence"] == "confident"
    assert data["text_answer"] == "The podcast room is on Floor 1."
    assert data["duration"] == 1.25
    assert base64.b64decode(data["audio_base64"]) == b"fake-wav-data"

    fake_llm.generate_answer.assert_called_once()
    context = fake_llm.generate_answer.call_args.args[1]
    assert "A: The podcast room is on Floor 1." in context


def test_answer_accepts_legacy_text_field():
    fake_retriever = MagicMock()
    fake_retriever.search.return_value = []

    with _patched_pipeline(fake_retriever):
        with TestClient(app) as client:
            response = client.post(
                "/api/answer",
                json={"text": "Hello?"},
            )

    assert response.status_code == 200
    assert response.json()["confidence"] == "unsure"


def test_answer_returns_unsure_when_no_documents_found():
    fake_retriever = MagicMock()
    fake_retriever.search.return_value = []

    fake_llm = MagicMock()

    with _patched_pipeline(
        fake_retriever,
        fake_llm,
        lambda _text: (b"fake-wav-data", 0.5),
    ) as (_, mock_tts):
        with TestClient(app) as client:
            response = client.post(
                "/api/answer",
                json={"question": "Who won the football World Cup?"},
            )

    assert response.status_code == 200
    data = response.json()
    assert data["confidence"] == "unsure"
    assert "tidak menemukan" in data["text_answer"]
    assert data["duration"] == 0.5
    fake_llm.generate_answer.assert_not_called()
    assert mock_tts.synthesize.call_args.args[0] == data["text_answer"]


def test_stt_returns_transcribed_text_and_language():
    with _patched_pipeline() as (mock_stt, _):
        mock_stt.transcribe.return_value = ("Halo, selamat datang.", "id")

        with TestClient(app) as client:
            response = client.post(
                "/api/stt",
                files={"audio": ("sample.wav", b"fake-audio-data", "audio/wav")},
            )

    assert response.status_code == 200
    assert response.json() == {
        "language": "id",
        "text": "Halo, selamat datang.",
    }
    mock_stt.transcribe.assert_called_once()


def test_answer_rejects_empty_question():
    with _patched_pipeline():
        with TestClient(app) as client:
            response = client.post(
                "/api/answer",
                json={"question": ""},
            )

    assert response.status_code == 422


def test_answer_rejects_whitespace_question():
    with _patched_pipeline():
        with TestClient(app) as client:
            response = client.post(
                "/api/answer",
                json={"question": "   "},
            )

    assert response.status_code == 422


def test_answer_rejects_overlong_question():
    with _patched_pipeline():
        with TestClient(app) as client:
            response = client.post(
                "/api/answer",
                json={"question": "a" * 2001},
            )

    assert response.status_code == 422


def test_stt_rejects_non_audio_file():
    with _patched_pipeline():
        with TestClient(app) as client:
            response = client.post(
                "/api/stt",
                files={
                    "audio": (
                        "document.txt",
                        b"This is not audio.",
                        "text/plain",
                    )
                },
            )

    assert response.status_code == 415
    assert response.json()["detail"] == (
        "Unsupported file type. Please upload an audio file."
    )


def test_stt_rejects_empty_audio_file():
    with _patched_pipeline():
        with TestClient(app) as client:
            response = client.post(
                "/api/stt",
                files={
                    "audio": (
                        "empty.wav",
                        b"",
                        "audio/wav",
                    )
                },
            )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Uploaded audio file is empty."
    )


def test_stt_rejects_oversized_audio_file():
    with _patched_pipeline():
        with TestClient(app) as client:
            response = client.post(
                "/api/stt",
                files={
                    "audio": (
                        "large.wav",
                        b"a" * (settings.MAX_AUDIO_SIZE + 1),
                        "audio/wav",
                    )
                },
            )

    assert response.status_code == 413
    assert response.json()["detail"] == (
        "Audio file is too large. Maximum size is 10 MB."
    )


def test_answer_returns_text_when_tts_fails():
    fake_retriever = MagicMock()
    fake_retriever.search.return_value = [
        {
            "document": "Where is the podcast room?",
            "metadata": {"answer": "The podcast room is on Floor 1."},
            "distance": 0.2,
        }
    ]

    fake_llm = MagicMock()
    fake_llm.generate_answer.return_value = AssistantResponse(
        confidence="confident",
        text_answer="The podcast room is on Floor 1.",
        text_tts="The podcast room is on floor one.",
    )

    def _boom(_text: str):
        raise RuntimeError("tts exploded")

    with _patched_pipeline(fake_retriever, fake_llm, _boom):
        with TestClient(app) as client:
            response = client.post(
                "/api/answer",
                json={"question": "Where is the podcast room?"},
            )

    assert response.status_code == 200
    data = response.json()
    assert data["confidence"] == "confident"
    assert data["text_answer"] == "The podcast room is on Floor 1."
    assert data["duration"] == 0.0
    assert data["audio_base64"] == ""


def test_lifespan_cleans_up_services():
    fake_retriever = MagicMock()
    fake_llm = MagicMock()
    fake_llm.client = MagicMock()

    with (
        patch("service.main.stt_service") as mock_stt,
        patch("service.main.tts_service") as mock_tts,
        patch("service.main.RetrieverService", return_value=fake_retriever),
        patch("service.main.LLMService", return_value=fake_llm),
    ):
        with TestClient(app):
            pass

        assert mock_stt.model is None
        assert mock_tts.tts is None
        assert mock_tts.voice_style is None
        assert fake_llm.client is None
        assert fake_retriever.client is None
        assert fake_retriever.collection is None
