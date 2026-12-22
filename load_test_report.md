# Load Test Report – Fraud Detection API

## 1. Overview

The purpose of this test was to evaluate the performance and reliability of the Fraud Detection API under simulated user traffic.

**Tool used:** Locust  
**API:** FastAPI  
**Test duration:** 30 seconds  
**Simulated users:** 10  
**User spawn rate:** 2 users per second  
**API workers:** 4  
**Model:** Random Forest Classifier

## 2. Performance Results

| Metric | Result |
|---|---:|
| Total requests | 3,651 |
| Failed requests | 0 |
| Failure rate | 0% |
| Requests per second | 122.98 |
| Average response time | 75 ms |
| 95th percentile latency | 150 ms |
| Maximum response time | 370 ms |

## 3. Endpoint Results

| Endpoint | Requests | Average response | P95 |
|---|---:|---:|---:|
| Valid predictions | 3,273 | 80 ms | 150 ms |
| Invalid predictions | 378 | 30 ms | 56 ms |

Invalid requests correctly returned HTTP 422, while valid requests returned HTTP 200.

## 4. Acceptance Criteria

| Requirement | Target | Actual | Result |
|---|---:|---:|---|
| Throughput | At least 50 req/s | 122.98 req/s | PASS |
| P95 latency | Below 200 ms | 150 ms | PASS |
| Failed requests | 0 expected | 0 | PASS |

## 5. Conclusion

The Fraud Detection API successfully handled the simulated workload of 10 users.

The API achieved 122.98 requests per second with a 95th percentile response time of 150 milliseconds. No request failures were recorded.

The API therefore met the required throughput and latency targets under this test configuration.

**Note:** Performance results depend on the test environment and number of simulated users.