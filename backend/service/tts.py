from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from supertonic import TTS

from common.config import settings


class TTSService:
    def __init__(self):
        self.tts = None
        self.voice_style = None

    def load_model(self):
        self.tts = TTS(auto_download=True)
        self.voice_style = self.tts.get_voice_style(
            voice_name=settings.TTS_VOICE
        )

    def synthesize(self, text: str) -> tuple[bytes, float]:
        if self.tts is None or self.voice_style is None:
            raise RuntimeError("TTS model has not been loaded")

        wav, duration = self.tts.synthesize(
            text,
            voice_style=self.voice_style,
            lang=settings.TTS_LANGUAGE,
        )

        duration_seconds = float(np.squeeze(duration))

        with TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "speech.wav"

            self.tts.save_audio(wav, str(output_path))

            return output_path.read_bytes(), duration_seconds
