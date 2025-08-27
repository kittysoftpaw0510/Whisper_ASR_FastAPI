import asyncio
import aiohttp

# -------------------------
# Configuration
# -------------------------
BASE_URL = "http://shobdo.ddns.net:3751"
USERNAME = "your_username"
PASSWORD = "your_password"
AUDIO_FILES = [
    "audio1.wav",
    "audio2.wav",
    "audio3.wav",
    "audio4.wav"
]  # Add as many as you like
MODEL_SIZE = "medium"

# -------------------------
# 1️⃣ Get auth token
# -------------------------
async def get_token():
    async with aiohttp.ClientSession() as session:
        payload = {"username": USERNAME, "password": PASSWORD}
        async with session.post(f"{BASE_URL}/auth/token", json=payload) as resp:
            data = await resp.json()
            return data["token"]

# -------------------------
# 2️⃣ Send single transcription request
# -------------------------
async def transcribe_file(session, file_path, token):
    headers = {"Authorization": f"Bearer {token}"}
    with open(file_path, "rb") as f:
        files = {"file": f}
        data = aiohttp.FormData()
        data.add_field("file", f, filename=file_path, content_type="audio/wav")
        url = f"{BASE_URL}/whisper/transcribe?model_size={MODEL_SIZE}"
        async with session.post(url, headers=headers, data=data) as resp:
            result = await resp.json()
            print(f"[{file_path}] {result}")
            return result

# -------------------------
# 3️⃣ Main function
# -------------------------
async def main():
    token = await get_token()
    async with aiohttp.ClientSession() as session:
        tasks = [transcribe_file(session, f, token) for f in AUDIO_FILES]
        results = await asyncio.gather(*tasks)
    print("All requests completed.")

# -------------------------
# Run demo
# -------------------------
if __name__ == "__main__":
    asyncio.run(main())
