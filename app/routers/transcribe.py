from fastapi import APIRouter, UploadFile
# from app.services.model_evaluation import evaluate_model
from app.services.transcription_service import TranscriptionService

router = APIRouter(prefix="/whisper", tags=["whisper"])

# Service for transcrive
transcription_service = TranscriptionService()
# transcriber = TranscriptionService(batch_size=4, batch_interval=0.2)

@router.get("/status")
async def status():
    """Check API health, loaded models, and batching info"""
    return {
        "status": "ok",
        "device": transcription_service.device if hasattr(transcription_service, "device") else "cpu",
        "models_loaded": list(transcription_service.models.keys()),
        "batch_queue_size": len(transcription_service.batch_queue),
        "batch_size": transcription_service.batch_size,
        "batch_interval": transcription_service.batch_interval
    }

@router.post("/transcribe")
async def transcribe(file: UploadFile, model_size: str = "tiny", language: str = None):
    result = await transcription_service.transcribe(file, model_size, language)
    return {"text": result}

# @router.get("/evaluate")
# async def evaluate(model_size: str = "tiny"):
#     result = await evaluate_model(transcription_service, model_size)
#     return {"text": result}