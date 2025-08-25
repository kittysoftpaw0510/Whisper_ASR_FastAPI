import sys
sys.path.insert(0, '/app')

from datetime import datetime, timedelta

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from jose import JWTError, jwt
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address
from sqlalchemy.orm import Session
from starlette.responses import JSONResponse
from fastapi.middleware.trustedhost import TrustedHostMiddleware

from app.utils.database import database_init
from app.services.crud import pwd_context
from app.services import crud
from app.config.config import config
from app.services.transcription_service import TranscriptionService

from app.routers import auth
from app.routers import transcribe
from app.routers import items

SECRET_KEY = config["SECRET_KEY"]
ALGORITHM = config["ALGORITHM"]

app = FastAPI(
    title="api.speechmatic.ai",
    description="API documentation",
    version="0.1.1",
    contact={
        "name": "Faria Azim",
        "email": "faria.azim@speechmatic.ai",
    },
)

# Service for transcrive
transcription_service = TranscriptionService()  

# Rate Limiter
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(
    RateLimitExceeded,
    lambda request, exc: JSONResponse(
        status_code=429,
        content={"detail": "Rate limit exceeded", "retry_after": exc.retry_after},
    ),
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=config["CORS_ALLOW_ORIGINS"],
    allow_credentials=config["CORS_ALLOW_CREDENTIALS"],
    allow_methods=config["CORS_ALLOW_METHODS"],
    allow_headers=config["CORS_ALLOW_HEADERS"],
)

# Add SlowAPI middleware
app.add_middleware(SlowAPIMiddleware)

app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["*"],
    # max_request_size=config["MAX_REQUEST_SIZE"]
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")


def get_current_user(
    db: Session = Depends(database_init.get_db), token: str = Depends(oauth2_scheme)
):
    credentials_exception = HTTPException(
        status_code=401,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        if username is None:
            raise credentials_exception
    except JWTError:
        raise credentials_exception
    user = crud.get_user_by_username(db, username=username)
    if user is None:
        raise credentials_exception
    return user


@app.get("/")
@limiter.limit(config["RATE_LIMIT"])
def read_root(request: Request):
    return {"message": "Welcome to the FastAPI application!"}

app.include_router(auth.router)
app.include_router(items.router, dependencies=[Depends(get_current_user)])
app.include_router(transcribe.router, dependencies=[Depends(get_current_user)])
# app.include_router(transcribe.router)

