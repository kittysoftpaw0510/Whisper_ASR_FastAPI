# api.speechmatic.ai

This is a FastAPI project that provides a RESTful API for managing resources.

## Requirements

- Python 3.10+
- FastAPI
- Uvicorn

## Installation

1. Clone the repository:
    ```bash
    git clone https://gitlab.com/speechmatic.ai/api.speechmatic.ai.git
    cd api.speechmatic.ai
    ```

2. Create a conda environment and activate it:
    ```bash
    conda create --name api-env python=3.10
    conda activate api-env
    ```

3. Install the dependencies:
    ```bash
    sudo apt-get install python3-pymysql
    pip install -e .
    ```

## Running the Application

Start the FastAPI application using Uvicorn:
```bash
uvicorn app.main:app --reload
```

The application will be available at `http://127.0.0.1:8000`.

## Project Structure

```
.
├── app
    ├── __init__.py
    ├── config
        └── config.py  # Configuration settings
    ├── database
        ├── models
            └── models.py  # Database models
        └── schemas
            └── schemas.py  # Database schemas
    ├── main.py  # Main entry point
    ├── routers
        ├── auth.py  # Authentication router
        └── transcribe.py  # Transcribe router
    ├── services
        ├── authentication.py  # Authentication service
        └── transcription_service.py  # Transcription service
    └── utils
        ├── database
            ├── database_base.py  # Database utility functions
            └── database_init.py  # Database initialization
        └── model
            └── model_download.py  # Model download utility

├── Dockerfile  # Docker configuration
├── README.md  # Project README
├── requirements-test.txt  # Test dependencies
├── requirements.txt  # Project dependencies
└── test
    └── test_client.py  # Test client for the API
```

## API Documentation

Once the application is running, you can access the interactive API documentation at:
- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

## Hosting on Google Cloud Run

1. Install the Google Cloud SDK and authenticate:
    ```bash
    gcloud auth login
    gcloud config set project [PROJECT_ID]
    ```

2. Build the Docker image:
    ```bash
    gcloud builds submit --tag gcr.io/[PROJECT_ID]/fastapi-app
    ```

3. Deploy to Cloud Run:
    ```bash
    gcloud run deploy --image gcr.io/[PROJECT_ID]/fastapi-app --platform managed
    ```

4. Follow the prompts to set the service name and region. Once deployed, you will receive a URL to access your application.

## Adding a New API Function

1. Create a new file in the `app/routers` directory, e.g., `new_function.py`:
    ```python
    from fastapi import APIRouter

    router = APIRouter()

    @router.get("/new-function")
    def new_function():
        return {"message": "This is a new API function"}
    ```

2. Include the new router in `app/main.py`:
    ```python
    from app.routers import new_function
    # ...existing code...
    app.include_router(new_function.router)
    ```

## Obtaining an Access Token

1. To obtain an access token, send a `POST` request to the `/token` endpoint with your credentials:
    ```bash
    curl -X POST "http://127.0.0.1:8000/token" -H "Content-Type: application/x-www-form-urlencoded" -d "username=yourusername&password=yourpassword"
    ```

2. The response will contain the access token:
    ```json
    {
        "access_token": "your_access_token",
        "token_type": "bearer"
    }
    ```

## Calling the API

### Using `curl`

1. To create an item:
    ```bash
    curl -X POST "http://127.0.0.1:8000/items/" -H "Content-Type: application/json" -H "Authorization: Bearer your_access_token" -d '{"name": "Test Item", "description": "This is a test item."}'
    ```

2. To read items:
    ```bash
    curl -X GET "http://127.0.0.1:8000/items/" -H "Authorization: Bearer your_access_token"
    ```

3. To read a specific item:
    ```bash
    curl -X GET "http://127.0.0.1:8000/items/{item_id}" -H "Authorization: Bearer your_access_token"
    ```

### Using Postman

1. Open Postman and create a new request.
2. Set the request type to `POST` and the URL to `http://127.0.0.1:8000/items/`.
3. Go to the `Body` tab, select `raw`, and set the type to `JSON`.
4. Enter the JSON data:
    ```json
    {
        "name": "Test Item",
        "description": "This is a test item."
    }
    ```
5. Go to the `Headers` tab and add a new key-value pair:
    - Key: `Authorization`
    - Value: `Bearer your_access_token`
6. Click `Send` to create the item.

7. To read items, create a new `GET` request with the URL `http://127.0.0.1:8000/items/`, add the `Authorization` header, and click `Send`.

8. To read a specific item, create a new `GET` request with the URL `http://127.0.0.1:8000/items/{item_id}`, add the `Authorization` header, and click `Send`.




git clone -b main https://gitlab.com/speechmatic.ai/api.shobdo.ai.git
cd api.speechmatic.ai

mv config_format.yaml config.yaml
nano config.yaml
# edit config.yaml with your values including secret key

tmux new -s dockerbuild
docker compose build
tmux attach -t dockerbuild

docker-compose build

docker-compose up -d

docker-compose logs -f api
docker-compose logs -f mysql

docker-compose down

docker exec -it api bash
docker exec -it mysql bash

USE_PIP_CACHE=false docker compose build

# install nccl
sudo apt-get install -y libnccl-dev
