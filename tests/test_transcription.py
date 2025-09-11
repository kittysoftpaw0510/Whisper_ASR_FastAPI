import pytest
import aiohttp
import asyncio
from api_shobdo_ai.services.transcription_service import TranscriptionService

@pytest.mark.asyncio
async def test_transcription_service(test_audio_file):
    """Test basic transcription functionality"""
    service = TranscriptionService()
    with open(test_audio_file, "rb") as f:
        result = await service.transcribe(f, model_size="medium")
    assert result["success"]
    assert isinstance(result["text"], str)

@pytest.mark.asyncio
async def test_batch_processing(test_audio_file):
    """Test concurrent transcription requests"""
    service = TranscriptionService(batch_size=4, batch_interval=0.2)
    
    async def process_file():
        with open(test_audio_file, "rb") as f:
            return await service.transcribe(f, model_size="medium")
    
    # Create multiple concurrent requests
    tasks = [process_file() for _ in range(5)]
    results = await asyncio.gather(*tasks)
    
    assert len(results) == 5
    for result in results:
        assert result["success"]
        assert isinstance(result["text"], str)

@pytest.mark.asyncio
async def test_mixed_models(test_audio_file):
    """Test transcription with different models"""
    service = TranscriptionService()
    models = ["medium", "large-v2"]
    results = []
    
    for model in models:
        with open(test_audio_file, "rb") as f:
            result = await service.transcribe(f, model_size=model)
            results.append(result)
    
    assert len(results) == len(models)
    for result in results:
        assert result["success"]
