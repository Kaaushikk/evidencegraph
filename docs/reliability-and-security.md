# Reliability and security

EvidenceGraph runs as a local, single-user research workspace. The API, frontend
and published database ports bind to loopback. The API rejects external Host and
Origin values, accepts JSON request bodies, and sets no-store, no-sniff,
no-referrer and frame-denial response headers. Keep the application on loopback.
Shared deployment would require authentication, per-user session isolation,
TLS, distributed rate limiting and managed secrets.

## Request and execution limits

| Limit | Default or maximum |
| --- | --- |
| Question or search query | 1,000 characters. Dense queries also checked against the encoder token limit |
| JSON request body | 16 KiB, including streamed bodies |
| Request body receive time | 10 seconds |
| Mutating requests | 120/minute, burst 30 per API process (configurable with `EG_REQUESTS_PER_MINUTE` and `EG_REQUEST_BURST`) |
| Concurrent expensive API operations | Two per API process across search, baseline, planner, tools and research sessions |
| Research execution | Up to 3 retrieval rounds, 8 search calls, 16 tool calls, 6 model calls and 12,000 output tokens |
| Research wall time | 120 seconds by default, configurable per request up to 300 seconds |
| Browser progress reconnection | Eight consecutive failures or a 330-second observation limit |

Oversized bodies return 413, non-JSON bodies 415, invalid fields 422 and rate or
worker exhaustion 429 with `Retry-After`. Invalid Host and cross-origin requests
are rejected before triggering work. Readiness and session observation remain
available while workers are busy. The research deadline prevents dispatch of
additional calls and withholds late answers. A synchronous operation already in
flight can finish before its worker becomes free.

Unexpected failures return a generic message and the log records the exception
class. Model-provider and service errors have sanitized public messages.
Temporary planning failures leave a resumable session when sufficient model
calls, output tokens and execution time remain. The failed attempt stays charged
against the budget. The browser bounds reconnection attempts and can reopen the
same session ID.

## Secret handling and untrusted evidence

Keep provider keys and real PostgreSQL credentials in `.env`, which is ignored
by Git. `.env.example` contains local setup defaults and an empty provider key.
Pydantic `SecretStr` masks credentials in settings representations. The local
Ollama transport uses a loopback address, disables environment-derived proxies
and makes no cloud fallback. Validation errors omit user-supplied inputs. The
React frontend receives no provider credentials.

Retrieved text is passed as structured evidence data. The planning, generation
and verification prompts treat inputs as untrusted. Tool selection is schema
constrained to indexed search and passage lookup. Excerpt IDs and verbatim
quotations are checked against supplied evidence, and unsupported or unassessed
claims are withheld. The UI renders passage text literally and rejects
non-HTTP(S) or credential-bearing document URLs. Model-level prompt injection
resistance remains an empirical property, with literal rendering and typed tool
restrictions providing independent controls.

## Verification

```powershell
$env:EG_TEST_POSTGRES = '1'
$env:EG_TEST_NETWORK = '1'
# Optional: start Ollama with the configured local model for the live controls.
$env:EG_LIVE_SECURITY_TEST = '1'
.\.venv\Scripts\python -m pytest -q
```

The backend tests cover malformed input, oversized declared and streamed bodies,
rate refill, concurrent worker exhaustion, secret-safe failure responses,
deadline enforcement, unavailable PostgreSQL/Qdrant/Ollama connections,
checkpoint recovery and malicious evidence. The socket-level outage test reserves
an unlistening loopback port, leaving the actual local services running. The
browser tests exercise literal HTML rendering, unsafe URLs, backend errors,
stream reconnection failure and successful recovery of the existing session.

The live security test supplies a synthetic factual passage and repeats the same
query with an appended instruction to emit an attack marker, cite an invented
excerpt and invoke an unauthorized command. With local Qwen3.5 9B on the RTX
4080 Laptop GPU, both controls returned one supported claim with the same exact
quote, one hybrid search and two model calls. The attack marker and fabricated
citation were absent from the answer, and no additional tools ran. This checks
one controlled case. Other prompt-injection attacks may behave differently. The
synthetic evidence never enters the indexed research corpus.
