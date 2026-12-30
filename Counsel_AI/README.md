# AI Legal Counsellor

    pip install -r requirements.txt
    cp .env.example .env                # then put your key in .env
    streamlit run app.py

Use the sidebar **Legal mode** switch to choose:
- **Non-RERA** (default): general Indian law outside RERA/MahaRERA.
- **RERA**: RERA/MahaRERA and Maharashtra real-estate matters.

Test the calculator: `python calc.py`

Run the tests: `python -m unittest discover -s tests`

If ChromaDB cannot start or a storage call fails, the app shows a "Memory storage is unavailable" page with the
error message, likely causes and a Retry button instead of a traceback.

Limits: no live MahaRERA search, no OCR. Nothing is saved unless you click Persist.
Text is sent to DeepSeek's servers; masking does not remove names or addresses.

## Streamlit Community Cloud
`.env` is not uploaded to GitHub. In the app's Settings > Secrets, add:

    DEEPSEEK_API_KEY = "your_key"

Make the app private.

## News, memory and personas
ChromaDB is loaded only when you click Retrieve From DB or Persist; the app starts without connecting to it.
Set TAVILY_API_KEY too. News fetch shows results first; click Persist to store them. Data is stored in `chroma_db/`.
Community Cloud can erase local files on restart, so set the CHROMA_* variables (Chroma Cloud) there.
Numbers and emails are masked before storage and before DeepSeek; names and addresses are not.
The first run downloads Chroma's embedding model.

## Agents (CrewAI)
Use Python 3.12 (also select it when deploying). One consultation makes at least 6 DeepSeek calls, more for long
documents or several personas. CrewAI telemetry and tracing are switched off in `agents.py`.
