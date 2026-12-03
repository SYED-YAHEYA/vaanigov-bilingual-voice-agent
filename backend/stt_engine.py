import io
import os
import time
from faster_whisper import WhisperModel


class BilingualSTTEngine:
    def __init__(self):
        model_size = os.getenv("WHISPER_MODEL_SIZE", "base")
        self.model = WhisperModel(model_size, device="cpu", compute_type="int8")
        self.domain_prompt = (
            "Vanakkam, Tamil Nadu e-Sevai citizen helpdesk. "
            "Income certificate, community certificate, ration card, patta transfer, "
            "grievance petition, bilingual Tamil and English conversation."
        )

    def transcribe(self, wav_bytes: bytes) -> dict:
        start = time.perf_counter()
        audio_stream = io.BytesIO(wav_bytes)
        segments, info = self.model.transcribe(
            audio_stream,
            beam_size=1,
            best_of=1,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 300},
            initial_prompt=self.domain_prompt,
        )
        transcript = " ".join(seg.text.strip() for seg in segments).strip()
        latency_ms = round((time.perf_counter() - start) * 1000, 1)

        return {
            "text": transcript,
            "detected_language": info.language or "en",
            "latency_ms": latency_ms,
        }
