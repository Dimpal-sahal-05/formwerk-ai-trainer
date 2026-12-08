from io import BytesIO
from gtts import gTTS


class TextToSpeech:
    def __init__(self):
        self._cache = {}

    def speak(self, text, lang="en"):
        cleaned = (text or "").strip()

        if not cleaned:
            return None

        cache_key = (cleaned, lang)
        if cache_key in self._cache:
            return self._cache[cache_key]
        
        buffer = BytesIO()

        gTTS(text=cleaned, lang=lang).write_to_fp(buffer)

        buffer.seek(0)

        audio_bytes = buffer.read()
        self._cache[cache_key] = audio_bytes
        return audio_bytes
    