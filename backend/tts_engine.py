import asyncio
import io
import re
import time
import edge_tts
from gtts import gTTS


class BilingualTTSEngine:
    def __init__(self):
        self.tamil_voice = "ta-IN-PallaviNeural"
        self.english_voice = "en-IN-NeerjaNeural"
        self.edge_ok = True

    def _has_tamil(self, text: str) -> bool:
        return any("\u0B80" <= ch <= "\u0BFF" for ch in text)

    def _select_voice(self, text: str) -> str:
        return self.tamil_voice if self._has_tamil(text) else self.english_voice

    def _clean_for_speech(self, text: str) -> str:
        cleaned = re.sub(r"[*_`#>-]", " ", text)
        return re.sub(r"\s+", " ", cleaned).strip()

    def _gtts_fallback(self, clean_text: str, is_tamil: bool) -> bytes:
        buf = io.BytesIO()
        tts = gTTS(text=clean_text, lang="ta" if is_tamil else "en", tld="co.in")
        tts.write_to_fp(buf)
        return buf.getvalue()

    async def synthesize_chunk(self, text: str) -> tuple[bytes, str, float]:
        start = time.perf_counter()
        clean_text = self._clean_for_speech(text)
        if not clean_text:
            return b"", self.english_voice, 0.0

        is_tamil = self._has_tamil(clean_text)
        voice = self._select_voice(clean_text)

        if self.edge_ok:
            try:
                communicate = edge_tts.Communicate(clean_text, voice=voice, rate="+8%")
                audio_buffer = bytearray()
                async for chunk in communicate.stream():
                    if chunk["type"] == "audio":
                        audio_buffer.extend(chunk["data"])
                if not audio_buffer:
                    raise RuntimeError("Empty audio buffer from Edge-TTS")
                latency_ms = round((time.perf_counter() - start) * 1000, 1)
                return bytes(audio_buffer), voice, latency_ms
            except Exception as exc:
                self.edge_ok = False
                print(f"Edge-TTS fallback triggered ({exc}); using fast gTTS Indian voice.")

        audio_bytes = await asyncio.to_thread(self._gtts_fallback, clean_text, is_tamil)
        fallback_label = "gTTS-ta-IN" if is_tamil else "gTTS-en-IN"
        latency_ms = round((time.perf_counter() - start) * 1000, 1)
        return audio_bytes, fallback_label, latency_ms
