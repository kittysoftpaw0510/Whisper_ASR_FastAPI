from fastapi import APIRouter, UploadFile
from app.services.transcription_service import TranscriptionService

router = APIRouter(prefix="/whisper", tags=["whisper"])

transcription_service = TranscriptionService()

@router.get("/status")
async def status():
    """Check API health and loaded models"""
    return {"status": "ok",
            "device": transcription_service.device,
            "models_loaded": list(transcription_service.models.keys())
    }

@router.post("/transcribe")
async def transcribe(file: UploadFile, model_size: str = "tiny"):
    result = await transcription_service.transcribe(file, model_size)
    return {"text": result}