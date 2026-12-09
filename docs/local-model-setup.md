# Local generation with Ollama

EvidenceGraph uses Qwen3.5 9B Q4_K_M locally for both cited baseline answers and structured
research planning. No OpenAI key, Ollama account or API credit is needed for this mode.
The initial runtime/model downloads require internet. Inference uses the local service.

## Windows setup

Install Ollama from https://ollama.com/download/windows or through Windows Package Manager:

```powershell
winget install --id Ollama.Ollama --exact --source winget --scope user
# Open a fresh PowerShell after installation if ollama is not on PATH yet.
ollama pull qwen3.5:9b-q4_K_M
cd C:\projects\evidencegraph
.\scripts\start-local-model.ps1 -WarmModel
```

The model tag currently downloads a Q4_K_M package of approximately 6.6 GB. Runtime
memory also includes context/KV cache and other allocations. Pin the model digest
reported by `/api/tags` alongside evaluation results; a tag alone is not immutable.

Set these entries in the existing `.env`, preserving other configuration:

```dotenv
EG_GENERATION_PROVIDER=ollama
EG_OLLAMA_URL=http://127.0.0.1:11434
EG_OLLAMA_MODEL=qwen3.5:9b-q4_K_M
EG_OLLAMA_THINKING=false
EG_OLLAMA_CONTEXT_TOKENS=16384
EG_ANSWER_MAX_OUTPUT_TOKENS=4096
EG_GENERATION_TIMEOUT_SECONDS=120
```

The fresh `.env.example` selects Ollama. For compatibility, a Settings instance with
no provider setting still defaults to OpenAI. The optional paid provider requires an
explicit `EG_GENERATION_PROVIDER=openai` choice plus a configured key and credit.
Neither provider silently falls back to the other. Restart the EvidenceGraph API
after configuration changes.

```powershell
docker compose up -d
.\.venv\Scripts\python -m uvicorn backend.main:app --host 127.0.0.1 --port 8013
# In another terminal, verify real generation and planning:
.\.venv\Scripts\python -m evaluations.run_acceptance --live --output docs/local-model-acceptance.json
ollama ps
```

## Laptop configuration and verification

G-Helper's Standard **GPU mode** enables the NVIDIA GPU alongside integrated graphics.
Keep the laptop plugged in for model inference. Eco disables the discrete GPU; Ultimate
is not required for CUDA inference. CPU performance/fan profiles are separate controls;
start with Balanced and adjust only if actual performance or noise warrants it.

Check `ollama ps` while a model is loaded. The PROCESSOR column reports CPU/GPU placement;
the local `/api/ps` endpoint additionally reports model size, VRAM allocation and context
length. A functioning chat alone does not prove GPU acceleration. Do not assume an
RTX 4080 **Laptop** GPU has the desktop model's memory: its standard configuration is 12 GB.
Leave memory headroom; simultaneous games or other GPU workloads can change placement.
The server keeps the model loaded for five idle minutes after a request, then unloads it.
The laptop does not need to stay awake between work sessions.

If the GPU was disabled or unavailable when Ollama started, its process may retain
CPU-only discovery even after the GPU becomes available. Quit Ollama from the tray,
confirm Standard mode and charger power, then start it again and recheck `ollama ps`.
The December 9 setup initially saw CPU-only operation and timed out; restarting after
the NVIDIA GPU became accessible restored CUDA discovery. No driver change was needed.
First CUDA initialization and cold model loading also exceeded the 120-second request
timeout once. Preloading with `-WarmModel` moves weight loading into an explicit startup
step; answer/planner requests retain their limits. A cold start is not representative
of warm inference. The preload call does not generate an answer or consume API credit.

## Generation behavior

The adapter uses native `/api/chat` with a Pydantic JSON schema, non-streaming output,
temperature 0, seed 42 and a 16,384-token context. The local configuration runs
Qwen3.5 without thinking, with a 4,096-token output cap. Optional private thinking
is discarded, not added to answers or action traces. Thinking is configurable; the
non-thinking 8B trial over-decomposed a focused question and misattributed some quotes.
Temperature/seed settings do not guarantee bitwise reproducibility across
runtime or hardware changes. Existing quote/citation checks are unchanged. Planner
schema, duplicate-action and budget checks are unchanged. No tools are sent to the model.

The local endpoint is restricted to HTTP loopback addresses. Requests send no API key,
ignore proxy environment settings, and make no automatic retry or paid/cloud fallback.
Missing server/model gives 503; timeout gives 504; incomplete, malformed or invalid
structured output fails closed. Model output may still be semantically wrong despite
valid JSON and matching quotations. Independent human evidence review remains necessary.

Full generated acceptance responses stay under ignored `data/acceptance/`. Committed
reports contain outcomes and model/runtime identifiers, not credentials or full papers.

## December 9 result and quality limits

Selected model: `qwen3.5:9b-q4_K_M`, digest
`56671c2ab9385f9cfcb404638e32cd62d88e3501d44822208363c010179a3c90`.
Ollama 0.40.21 placed the loaded text model entirely on GPU at the 16,384-token setting,
with approximately 6.15 GB reported by `/api/ps`. All four development smoke cases
passed their status, quote/schema and subquestion-count checks. The focused plan had
one subquestion; the comparison plan had three. A first Qwen3 8B candidate had failed
planning/attribution checks; its findings remain in `local-model-initial-review.json`.

These are development checks after prompt changes, not a controlled model benchmark
or held-out evaluation. The selected model's comparison still contains an assistant-
flagged attribution/generalization issue: it describes an experiment-specific heuristic
as ReAct self-reflection, despite the cited context distinguishing baseline resets from
Reflexion reflection. See `local-model-review.json`. Exact quote checks cannot establish
entailment. Independent human annotation review and the planned semantic verifier remain
open; do not describe the four smoke checks as proven answer accuracy.

## References

- Ollama Windows: https://docs.ollama.com/windows
- Ollama structured output: https://docs.ollama.com/capabilities/structured-outputs
- Ollama running models: https://docs.ollama.com/api/ps
- Qwen3.5 9B package: https://ollama.com/library/qwen3.5:9b-q4_K_M
- G-Helper GPU modes: https://github.com/seerge/g-helper/blob/main/docs/README.md
