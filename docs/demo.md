# Application demonstration

[Watch the recorded EvidenceGraph demonstration](evidencegraph-demo.webm).
The 2 minute 38 second video records the actual React application running
against the local FastAPI, Qdrant, PostgreSQL and Ollama services.

The demonstration asks how ReAct and Reflexion differ in their use of feedback.
The saved research run executed seven searches in three rounds and returned two
cited claims with six exact quotations from both papers. The recording shows
the progress updates, the cited answer, an original passage, the action trace,
and the completed session surviving a browser refresh. The final frame reports
the historical matched comparison of dense, hybrid and adaptive retrieval.
The answer and citation text were checked against the pinned native corpus;
semantic answer quality remains subject to the documented evaluation limitations.

## Reproduce the recording

Start the application and local model using the [local deployment guide](local-deployment.md).
Build the frontend and keep its preview running on port 4173. From `frontend`:

```powershell
npx playwright install ffmpeg
node record-demo.mjs ../work/evidencegraph-demo.webm
```

The script uses an installed Chrome browser and performs a new live research
request. Set `PLAYWRIGHT_CHANNEL` to another installed Chromium-based channel
if needed. The timing of the recorded research depends on inference speed.
The script does not mock the answer, and checks that a completed cited result
was persisted before proceeding to the evidence and action trace views.
