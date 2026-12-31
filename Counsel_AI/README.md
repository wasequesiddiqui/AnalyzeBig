# AI Legal Counsellor

    pip install -r requirements.txt
    cp .env.example .env                # then put your key in .env
    streamlit run app.py

Use the sidebar **Legal mode** switch to choose:
- **Non-RERA** (default): general Indian law outside RERA/MahaRERA.
- **RERA**: RERA/MahaRERA and Maharashtra real-estate matters.

Test the calculator: `python calc.py`

Run the tests: `python -m unittest discover -s tests`

If Qdrant Cloud cannot be reached or a storage call fails, the app shows a "Memory storage is unavailable" page
with the error message, likely causes and a Retry button instead of a traceback.

Limits: no live MahaRERA search, no OCR. Nothing is saved unless you click Persist.
Text is sent to DeepSeek's servers; masking does not remove names or addresses.

## Streamlit Community Cloud
`.env` is not uploaded to GitHub. In the app's Settings > Secrets, add:

    DEEPSEEK_API_KEY = "your_key"
    QDRANT_CLUSTER_EP = "https://your-cluster.cloud.qdrant.io"
    QDRANT_API_KEY = "your_qdrant_key"
    TAVILY_API_KEY = "your_tavily_key"

Make the app private.

## News, memory and personas
Storage is one Qdrant Cloud collection, `legal_council_decision_repo` (recorded in `quadrant_settings.txt`). Advice,
news, persona profiles and case excerpts share it and are kept apart by the payload field `store`. Search is
hybrid: dense `sentence-transformers/all-MiniLM-L6-v2` (384-d) plus sparse `Qdrant/bm25`, both computed by Qdrant
Cloud Inference, fused with reciprocal rank fusion.
Qdrant is loaded only when you click Retrieve From DB or Persist; the app starts without connecting to it.
Set TAVILY_API_KEY too. News fetch shows results first; click Persist to store them.
Set QDRANT_CLUSTER_EP (or QDRANT_ENDPOINT) and QDRANT_API_KEY in `.env`; the old QUADRANT_* names are still read.
`python qdrant_store.py` prints the collection settings and payload indexes; `python qdrant_store.py --recreate`
rebuilds the collection while it is empty.
Numbers and emails are masked before storage and before DeepSeek; names and addresses are not.
`python tests\test_qdrant_connection.py` runs the connection tests; live checks skip themselves without credentials.

## Agents (CrewAI)
Use Python 3.12 (also select it when deploying). One consultation makes at least 6 DeepSeek calls, more for long
documents or several personas. CrewAI telemetry and tracing are switched off in `agents.py`.
