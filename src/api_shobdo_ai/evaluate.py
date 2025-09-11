import asyncio

from app.training.evaluation import evaluate_async

if __name__ == "__main__":
    asyncio.run(evaluate_async())
