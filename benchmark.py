
import httpx
import time
import statistics

url = "http://localhost:8000/predict"

payload = {
    "features": [500, 2, 1, 0.85]
}

times = []

with httpx.Client() as client:
    for i in range(20):
        start = time.perf_counter()

        response = client.post(url, json=payload)

        elapsed = (time.perf_counter() - start) * 1000
        times.append(elapsed)

        print(f"Request {i + 1}: {elapsed:.2f} ms | Status: {response.status_code}")

print("\nRESULTS")
print(f"Average: {statistics.mean(times):.2f} ms")
print(f"Minimum: {min(times):.2f} ms")
print(f"Maximum: {max(times):.2f} ms")
