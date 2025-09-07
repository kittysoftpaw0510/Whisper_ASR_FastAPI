from fastapi import APIRouter, UploadFile, HTTPException
from fastapi import status as http_status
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
        **transcription_service.get_status(),
    }

@router.post("/transcribe")
async def transcribe(file: UploadFile, model_size: str = "tiny", language: str = None):
    result = await transcription_service.transcribe(file, model_size, language)

    if not result.get("success", False):
        code = http_status.HTTP_500_INTERNAL_SERVER_ERROR
        raise HTTPException(status_code=code, detail=result.get("error") or "Transcription failed")

    return result

# @router.get("/evaluate")
# async def evaluate(model_size: str = "tiny"):
#     result = await evaluate_model(transcription_service, model_size)
#     return {"text": result}