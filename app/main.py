import os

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
from app.services import authentication

from app.routers import auth
from app.routers import transcribe

from dotenv import load_dotenv

load_dotenv()

SECRET_KEY = os.getenv("SECRET_KEY")
ALGORITHM = os.getenv("ALGORITHM")

CORS_ALLOW_ORIGINS = os.getenv("CORS_ALLOW_ORIGINS")
CORS_ALLOW_CREDENTIALS = os.getenv("CORS_ALLOW_CREDENTIALS")
CORS_ALLOW_METHODS = os.getenv("CORS_ALLOW_METHODS")
CORS_ALLOW_HEADERS = os.getenv("CORS_ALLOW_HEADERS")

RATE_LIMIT = os.getenv("RATE_LIMIT")
MAX_REQUEST_SIZE = int(os.getenv("MAX_REQUEST_SIZE"))

app = FastAPI(
    title="api.shobdo.ai",
    description="API documentation",
    version="1.0.0",
    contact={
        "name": "Faria Azim",
        "email": "faria.azim@speechmatic.ai",
    },
)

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
    allow_origins=CORS_ALLOW_ORIGINS,
    allow_credentials=CORS_ALLOW_CREDENTIALS,
    allow_methods=CORS_ALLOW_METHODS,
    allow_headers=CORS_ALLOW_HEADERS
)

# Add SlowAPI middleware
app.add_middleware(SlowAPIMiddleware)

app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["*"],
    # max_request_size=MAX_REQUEST_SIZE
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
    user = authentication.get_user_by_username(db, username=username)
    if user is None:
        raise credentials_exception
    return user


@app.get("/")
@limiter.limit(RATE_LIMIT)
def read_root(request: Request):
    return {"message": "Welcome to the FastAPI application!"}

app.include_router(auth.router)
app.include_router(transcribe.router, dependencies=[Depends(get_current_user)])
# app.include_router(transcribe.router)

