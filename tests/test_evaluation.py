import pytest
from api_shobdo_ai.evaluate import evaluate_transcription

def test_evaluation_english(test_audio_file):
    """Test English transcription evaluation"""
    # Test with sample audio
    result = evaluate_transcription(test_audio_file, "en")
    assert isinstance(result, dict)
    assert "wer" in result
    assert "mer" in result
    assert "wil" in result
    assert 0 <= result["wer"] <= 1
    
@pytest.mark.asyncio
async def test_evaluation_batch(test_audio_files):
    """Test batch evaluation"""
    results = []
    for audio_file in test_audio_files:
        result = evaluate_transcription(audio_file, "en")
        results.append(result)
        
    assert len(results) == len(test_audio_files)
    for result in results:
        assert isinstance(result, dict)
        assert "wer" in result
