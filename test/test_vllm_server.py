import io

import numpy as np
from openai import OpenAI
from scipy.io.wavfile import write

# Create a client pointing to the local vLLM server
client = OpenAI(
    api_key="EMPTY",  # vLLM doesn't need a real API key
    base_url="http://localhost:8001/v1",  # for medium model
)


def transcribe_audio(audio_array, sample_rate=16000, language=None):
    # Create an in-memory audio file
    buffer = io.BytesIO()
    write(buffer, sample_rate, audio_array.astype(np.float32))
    buffer.seek(0)

    try:
        # Call the vLLM server
        response = client.audio.transcriptions.create(
            file=buffer,
            model="~/Downloads/models--openai--whisper-large-v2/snapshots/ae4642769ce2ad8fc292556ccea8e901f1530655/",  # local model path
            language=language,
        )
        return {"success": True, "text": response.text}
    except Exception as e:
        return {"success": False, "error": str(e)}


# Example usage
if __name__ == "__main__":
    # Load your audio file here
    from pedalboard.io import AudioFile

    with AudioFile("test/sample_sentence.wav") as f:
        audio = f.read(f.frames)
        sample_rate = f.samplerate

    # If stereo, convert to mono
    if audio.ndim > 1:
        audio = audio[0]

    result = transcribe_audio(audio, sample_rate)
    print(result)
