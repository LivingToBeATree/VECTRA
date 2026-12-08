from common.config import settings


class STTService:
    def __init__(self):
        self.model = None

    def load_model(self):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(
            settings.STT_MODEL,
            device=settings.STT_DEVICE,
            compute_type=settings.STT_COMPUTE_TYPE,
        )

    def transcribe(self, audio_path: str) -> tuple[str, str]:
        if self.model is None:
            raise RuntimeError("STT model has not been loaded")

        segments, info = self.model.transcribe(
            audio_path,
            beam_size=5,
            multilingual=True,
        )

        text = " ".join(segment.text.strip() for segment in segments)

        return text, info.language
