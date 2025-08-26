import requests

# Token generation
url = "http://shobdo.ddns.net:3751/auth/token"
payload = {"username": "your_username", "password": "your_password"}
response = requests.post(url, json=payload)
token = response.json()["token"]

# Transcribe
url = "http://shobdo.ddns.net:3751/whisper/transcribe?model_size=medium"
payload = {"audio_file": "path/to/audio/file.wav", "token": token}
response = requests.post(url, json=payload)
transcribed_text = response.json()["transcribed_text"]