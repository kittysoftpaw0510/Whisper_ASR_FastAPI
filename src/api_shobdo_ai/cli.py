from api_shobdo_ai.main import app


def main():
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=3751)


if __name__ == "__main__":
    main()
