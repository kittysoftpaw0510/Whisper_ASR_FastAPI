import asyncio
import time
from datetime import datetime
from pathlib import Path

import aiohttp


async def send_request(session, request_id):
    start_time = time.time()
    try:
        # Prepare the form data
        data = aiohttp.FormData()
        data.add_field(
            "file",
            open("./biggani_cropped.wav", "rb"),
            filename="biggani_cropped.wav",
            content_type="audio/wav",
        )
        data.add_field("model", "./bengali-whisper")

        async with session.post(
            "http://localhost:8000/v1/audio/transcriptions", data=data
        ) as response:
            result = await response.json()
            duration = time.time() - start_time
            return {
                "request_id": request_id,
                "status": response.status,
                "duration": duration,
                "result": result,
                "transcript": result.get("text", ""),
            }
    except Exception as e:
        duration = time.time() - start_time
        return {
            "request_id": request_id,
            "status": "error",
            "duration": duration,
            "error": str(e),
            "transcript": None,
        }


async def stress_test(n_requests):
    print(f"\nStarting stress test at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    wall_start = time.time()

    async with aiohttp.ClientSession() as session:
        start_time = time.time()

        # Create all requests
        tasks = [send_request(session, i) for i in range(n_requests)]

        # Wait for all requests to complete
        results = await asyncio.gather(*tasks)

        total_time = time.time() - start_time
        wall_time = time.time() - wall_start

        # Analyze results
        successful = sum(1 for r in results if r["status"] == 200)
        failed = n_requests - successful
        durations = [r["duration"] for r in results]
        avg_duration = sum(durations) / len(durations)

        print(f"\n{'='*50}")
        print(f"Stress Test Results:")
        print(f"{'='*50}")
        print(f"Total Requests: {n_requests}")
        print(f"Successful: {successful}")
        print(f"Failed: {failed}")
        print(f"Processing Time: {total_time:.2f}s")
        print(f"Wall Clock Time: {wall_time:.2f}s")
        print(f"Average Request Duration: {avg_duration:.2f}s")
        print(f"Requests per second: {n_requests/wall_time:.2f}")

        # Print individual request results with transcripts
        print(f"\n{'='*50}")
        print(f"Individual Request Results:")
        print(f"{'='*50}")
        for r in results:
            print(f"\nRequest {r['request_id']}:")
            print(f"Status: {r['status']}")
            print(f"Duration: {r['duration']:.2f}s")
            if r["status"] == "error":
                print(f"Error: {r['error']}")
            else:
                print(f"Transcript: {r['transcript']}")
                print(f"Transcript length: {len(r['transcript'])}")

        # Compare transcripts for consistency
        print(f"\n{'='*50}")
        print(f"Transcript Consistency Check:")
        print(f"{'='*50}")

        successful_transcripts = [
            r["transcript"] for r in results if r["status"] == 200
        ]
        if successful_transcripts:
            first_transcript = successful_transcripts[0]
            all_match = all(t == first_transcript for t in successful_transcripts)
            print(f"All transcripts identical: {all_match}")
            if not all_match:
                print("\nUnique transcripts found:")
                unique_transcripts = set(successful_transcripts)
                for i, transcript in enumerate(unique_transcripts, 1):
                    print(f"\nVariant {i}:")
                    print(transcript)

        print(f"\nTest completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    N_REQUESTS = 100  # Number of concurrent requests

    asyncio.run(stress_test(N_REQUESTS))
