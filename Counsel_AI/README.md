# RERA Legal Counsellor

    pip install -r requirements.txt
    cp .env.example .env                # then put your key in .env
    streamlit run app.py

Test the calculator: `python calc.py`

Limits: no live MahaRERA search, no OCR, nothing is saved between sessions.
Text is sent to DeepSeek's servers; masking does not remove names or addresses.

## Streamlit Community Cloud
`.env` is not uploaded to GitHub. In the app's Settings > Secrets, add:

    DEEPSEEK_API_KEY = "your_key"

Make the app private.

## News, memory and personas
Set TAVILY_API_KEY too. Data is stored in `chroma_db/`. Community Cloud can erase local files on restart,
so set the CHROMA_* variables (Chroma Cloud) there. Numbers and emails are masked before storage and before DeepSeek; names and addresses are not.
The first run downloads Chroma's embedding model.

## Agents (CrewAI)
Use Python 3.12 (also select it when deploying). One consultation makes at least 6 DeepSeek calls, more for long
documents or several personas. CrewAI telemetry and tracing are switched off in `agents.py`.
