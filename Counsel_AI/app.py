import functools, html, json, os
from datetime import date
import pandas as pd
import streamlit as st
from calc import interest
from core import (StorageUnavailable, all_docs, clear_cache, delete, find,
                  read_file, save, to_docx, upsert)
import agents
from prompts import TASK_MODES_BY_MODE

st.set_page_config(page_title="AI Legal Counsellor", page_icon="⚖️", layout="wide")

APP_CSS = """
<style>
header[data-testid="stHeader"] {background-color: #778873;}
header[data-testid="stHeader"] button,
header[data-testid="stHeader"] [data-testid="stToolbar"],
header[data-testid="stHeader"] [data-testid="stAppDeployButton"] {color: #FFFFFF;}
</style>
"""

st.markdown(APP_CSS, unsafe_allow_html=True)

STAGE_LABELS = {"import": "Loading the Qdrant client", "connect": "Connecting to Qdrant Cloud",
                "collection": "Opening the collection", "index": "Checking payload indexes",
                "query": "Reading saved memory", "write": "Saving to memory", "health": "Startup check"}

CASE_LABELS = {
    "RERA": ["Project and MahaRERA number", "Promoter or lender", "Your role", "Agreement possession date",
             "Registered completion date and extensions", "Construction and OC status"],
    "Non-RERA": ["Matter type and forum", "Opposing party or authority", "Your role", "Key dates and limitation",
                 "Contract or notice details", "Case or notice status"],
}

NEWS_TOPICS = {
    "RERA": "MahaRERA delayed possession refund",
    "Non-RERA": "High Court contract and consumer dispute judgment",
}

CALC_UI = {
    "RERA": {
        "caption": "Enter each payment, then the rate that applies (in Maharashtra, usually SBI highest MCLR + 2%).",
        "claims": ["Delay interest (keeping the flat)", "Refund with interest"],
        "rate": "SBI highest MCLR % (check sbi.co.in)",
        "floor": "Promised possession date",
        "warning": "Enter the MCLR and at least one payment amount.",
        "margin": True,
    },
    "Non-RERA": {
        "caption": "Enter each payment, then the interest rate that applies (the contractual, agreed or statutory rate).",
        "claims": ["Interest on delayed payment", "Refund with interest"],
        "rate": "Interest rate % per year",
        "floor": "Interest starts from",
        "warning": "Enter the rate and at least one payment amount.",
        "margin": False,
    },
}

FAILURE_CSS = """
<style>
.storage-failure {max-width: 760px; margin: 4vh auto 0; padding: 2.2rem 2.4rem; border-radius: 16px;
  background: #fffdf9; border: 1px solid #eadfd7; border-left: 6px solid #7A1F2B;
  box-shadow: 0 12px 34px rgba(90, 24, 35, .10); font-family: Georgia, 'Times New Roman', serif;}
.storage-failure .storage-icon {font-size: 2.4rem; line-height: 1;}
.storage-failure h1 {color: #7A1F2B; font-size: 1.7rem; margin: .5rem 0 .2rem; font-weight: 700; letter-spacing: .2px;}
.storage-failure .storage-sub {color: #5d4a4f; font-size: 1rem; margin-bottom: 1.2rem; line-height: 1.55;}
.storage-failure .storage-label {font-size: .78rem; letter-spacing: .12em; text-transform: uppercase;
  color: #9a6a72; margin-bottom: .45rem; font-weight: 700;}
.storage-error-box {max-height: 300px; overflow-y: auto; padding: 1rem 1.15rem; border-radius: 10px;
  background: linear-gradient(180deg, #fbf3f1 0%, #f7ebe8 100%); border: 1px solid #e6c9c4;
  color: #7A1F2B; font-family: 'Segoe UI', Tahoma, sans-serif; font-size: .95rem; line-height: 1.55;
  white-space: pre-wrap; word-break: break-word; scrollbar-width: thin; scrollbar-color: #c99299 #f7ebe8;}
.storage-error-box::-webkit-scrollbar {width: 9px;}
.storage-error-box::-webkit-scrollbar-track {background: #f7ebe8; border-radius: 8px;}
.storage-error-box::-webkit-scrollbar-thumb {background: #c99299; border-radius: 8px;}
.storage-error-box::-webkit-scrollbar-thumb:hover {background: #7A1F2B;}
.storage-hints {margin: 1.05rem 0 .2rem; padding-left: 1.1rem; color: #5d4a4f; font-size: .92rem; line-height: 1.6;}
.storage-hints li {margin-bottom: .25rem;}
</style>
"""

def storage_failure_page(err):
    stage = STAGE_LABELS.get(getattr(err, "stage", ""), "Running storage")
    detail = getattr(err, "detail", None) or str(err)
    message = f"{stage}\n{detail}"
    st.markdown(FAILURE_CSS, unsafe_allow_html=True)
    st.markdown(f"""
        <div class="storage-failure">
          <div class="storage-icon">⚠️</div>
          <h1>Memory storage is unavailable</h1>
          <p class="storage-sub">Qdrant Cloud powers Persona studio, the news library and saved advice.
          The document tools can wait while storage is fixed.</p>
          <div class="storage-label">Error message</div>
          <div class="storage-error-box" role="alert" tabindex="0">{html.escape(message)}</div>
          <ul class="storage-hints">
            <li>Check <code>QDRANT_CLUSTER_EP</code> (or <code>QDRANT_ENDPOINT</code>) and <code>QDRANT_API_KEY</code>
            in <code>.env</code> or in the app's Secrets.</li>
            <li>Collection mismatch: run <code>python qdrant_store.py --recreate</code> while the collection is empty.</li>
            <li>Embedding or network failures appear here too; embeddings are computed by Qdrant Cloud Inference.</li>
          </ul>
        </div>
        """, unsafe_allow_html=True)
    _, retry_col, _ = st.columns([1, 1, 1])
    with retry_col:
        st.button("Retry", on_click=clear_cache, key="storage-retry", use_container_width=True)
    with st.expander("Technical details"):
        st.code(f"stage: {getattr(err, 'stage', 'unknown')}\ndetail: {detail}", language="text")

def storage_guard(page_fn):
    @functools.wraps(page_fn)
    def wrapper(*args, **kwargs):
        try:
            return page_fn(*args, **kwargs)
        except StorageUnavailable as err:
            storage_failure_page(err)
    return wrapper

def personas():
    documents, metadatas = all_docs("personas")
    return {m["name"]: d for d, m in zip(documents, metadatas)}

if not os.getenv("DEEPSEEK_API_KEY"):
    st.error("Set DEEPSEEK_API_KEY in .env or in the app's Secrets."); st.stop()

with st.sidebar:
    uploads = st.file_uploader("Documents to analyse", type=["pdf", "docx", "txt"], accept_multiple_files=True)
    legal_mode = st.selectbox("Legal mode", ["Non-RERA", "RERA"])
    model = st.selectbox("Model", ["deepseek-v4-pro", "deepseek-flash"])

@storage_guard
def consult():
    st.title("Consult")
    st.caption("AI-generated guidance, not legal advice. Verify before you act or file.")
    flash = st.session_state.pop("consult_flash", None)
    if flash:
        st.success(flash)
    saved = st.session_state.setdefault("personas_cache", {})
    task_modes = TASK_MODES_BY_MODE[legal_mode]
    task = st.radio("Task", list(task_modes), horizontal=True)
    chosen = st.multiselect("Personas (each gives its own analysis)", list(saved))
    matter = st.text_input("Matter name", "My matter")
    facts = st.text_area("Facts, dates and your role")
    with st.expander("Case file and verified sources"):
        labels = CASE_LABELS[legal_mode]
        case = {x: st.text_input(x) for x in labels}
        sources = st.text_area("VERIFIED SOURCES: paste order or circular text you have checked")
    use_news = st.checkbox("Use saved news decisions", True)
    use_past = st.checkbox("Use earlier advice on this matter", False)
    history = st.session_state.setdefault("history", {}).setdefault(matter, [])
    st.caption("Qdrant is only read or written when you click these buttons.")
    mem_a, mem_b = st.columns(2)
    retrieve = mem_a.button("Retrieve From DB", key="consult-retrieve", use_container_width=True)
    persist = mem_b.button("Persist", key="consult-persist", use_container_width=True)
    if retrieve:
        saved = personas()
        st.session_state["personas_cache"] = saved
        query = next((text for who, text in reversed(history) if who == "user"), "") or facts or matter
        news_rows = find("news", query, 6) if use_news else []
        prior_rows = find("advice", query, 3, {"matter": matter}) if use_past else []
        case_rows = {n: find("cases", query, 5, {"persona": n}) for n in chosen if n in saved}
        st.session_state.setdefault("retrieved", {})[matter] = {"news": news_rows, "prior": prior_rows,
                                                               "cases": case_rows}
        st.session_state["consult_flash"] = (f"Retrieved {len(saved)} personas, {len(news_rows)} news items and "
                                             f"{len(prior_rows)} earlier advice entries.")
        st.rerun()
    if persist:
        last = st.session_state.get("last_consult")
        if not last:
            st.info("Ask a question first; there is nothing to persist yet.")
        else:
            meta = {"matter": last["matter"], "date": str(date.today()), "mode": last.get("mode", legal_mode)}
            save("advice", last["answer"], {**meta, "kind": "advice"})
            save("advice", f"Question: {last['question']}\nFacts: {last['facts']}\nNews used: {last['news']}",
                 {**meta, "kind": "context"})
            st.success(f"Saved the last answer for {last['matter']} to Qdrant Cloud.")
    q = st.chat_input("Ask about the uploaded documents")
    for who, text in history:
        st.chat_message(who).markdown(text)
    if not q:
        if history:
            st.download_button("Download last answer as Word", to_docx(history[-1][1]), "advice.docx")
        return
    doc = "\n\n".join(f"FILE: {f.name}\n{read_file(f)}" for f in uploads or [])
    rec = st.session_state.get("retrieved", {}).get(matter, {})
    news = "\n".join(d for d, _ in rec.get("news", [])) if use_news else ""
    past = "\n".join(d for d, _ in rec.get("prior", [])) if use_past else ""
    details = "\n".join(f"{k}: {v}" for k, v in case.items() if v)
    context = (f"Legal mode: {legal_mode}\n{details}\nFacts: {facts}\n"
               f"Calculator: {st.session_state.get('calc', 'not run')}\n"
               f"<VERIFIED SOURCES>\n{sources}\n</VERIFIED SOURCES>\n<NEWS>\n{news}\n</NEWS>\n"
               f"<PRIOR ADVICE>\n{past}\n</PRIOR ADVICE>\nConversation so far: {history[-4:]}")
    st.chat_message("user").markdown(q)
    try:
        people = {n: (saved[n], "\n---\n".join(d for d, _ in rec.get("cases", {}).get(n, [])))
                  for n in chosen if n in saved}
        with st.status("Agents at work", expanded=True) as status:
            answers, notes = agents.consult(q, context, doc, task_modes[task], people, model, status.write,
                                            legal_mode=legal_mode)
            status.update(label="Done", state="complete", expanded=False)
    except StorageUnavailable:
        raise
    except Exception as e:
        st.error(f"The agents could not finish: {e}"); return
    answer = "\n\n".join(f"### {title}\n{text}" for title, text in answers)
    st.chat_message("assistant").markdown(answer)
    with st.expander("What each specialist found"):
        st.markdown(agents.merge(notes))
    history.extend([("user", q), ("assistant", answer)])
    st.session_state["last_consult"] = {"matter": matter, "question": q, "answer": answer,
                                        "facts": facts, "news": news, "mode": legal_mode}

@storage_guard
def persona_page():
    st.title("Persona studio")
    st.write("Upload one lawyer's case files. The app profiles their reasoning; the model itself is not retrained.")
    saved = st.session_state.setdefault("personas_cache", {})
    if st.button("Retrieve From DB", key="persona-retrieve"):
        saved = personas()
        st.session_state["personas_cache"] = saved
        st.info(f"Retrieved {len(saved)} personas from Qdrant Cloud.")
    name = st.text_input("Persona name")
    files = st.file_uploader("Case files", type=["pdf", "docx", "txt"], accept_multiple_files=True, key="cases")
    if st.button("Analyse case files") and name and files:
        texts = {f.name: read_file(f) for f in files}
        if any(len(t) > 80_000 for t in texts.values()):
            st.warning("Only the first 80,000 characters of each long file are profiled.")
        with st.spinner(f"{len(texts) * 3} analyst agents are working in parallel..."):
            try:
                st.session_state.draft = (name, agents.build_persona(name, texts, model, legal_mode=legal_mode), texts)
            except StorageUnavailable:
                raise
            except Exception as e:
                st.error(f"Persona analysis failed: {e}")
    if "draft" in st.session_state:
        who, profile, texts = st.session_state.draft
        profile = st.text_area(f"Profile of {who} (edit before saving)", profile, height=400)
        if st.button("Persist", key="persona-persist"):
            delete("cases", where={"persona": who})
            for fname, text in texts.items():
                save("cases", text, {"persona": who, "file": fname})
            upsert("personas", ids=[who], documents=[profile], metadatas=[{"name": who}])
            st.session_state.setdefault("personas_cache", {})[who] = profile
            del st.session_state.draft
            st.success(f"Saved {who}. Select it on the Consult page.")
    if not saved:
        st.caption("Click Retrieve From DB to list saved personas.")
    for who, profile in saved.items():
        with st.expander(who):
            st.markdown(profile)
            if st.button("Delete persona", key=who):
                delete("personas", ids=[who]); delete("cases", where={"persona": who})
                st.session_state.get("personas_cache", {}).pop(who, None)
                st.rerun()

@storage_guard
def news_page():
    st.title("News and judicial outcomes")
    topic = st.text_input("Topic (no personal names or account details)", NEWS_TOPICS[legal_mode])
    if st.button("Fetch latest news"):
        if not os.getenv("TAVILY_API_KEY"):
            st.error("Set TAVILY_API_KEY."); return
        with st.spinner("Searching and extracting decisions..."):
            try:
                count, items, brief = agents.research_news(topic, model, legal_mode=legal_mode)
            except StorageUnavailable:
                raise
            except Exception as e:
                st.error(f"News fetch failed: {e}"); return
        st.session_state["pending_news"] = {"topic": topic, "items": items, "count": count, "brief": brief,
                                            "mode": legal_mode}
    pending = st.session_state.get("pending_news")
    if pending:
        st.info(f"{pending['count']} articles found, {len(pending['items'])} report a decision. "
                f"Click Persist to save them for use in Consult.")
        st.markdown(pending["brief"])
        for i in sorted(pending["items"], key=lambda x: str(x["published"]), reverse=True):
            st.subheader(i["title"])
            st.write(f"{i.get('court')} {i.get('decision_date')}: {i.get('outcome')}")
            st.markdown(f"[Read the source]({i['url']})")
        if st.button("Persist", key="news-persist"):
            for i in pending["items"]:
                save("news", json.dumps(i, ensure_ascii=False),
                     {"url": i["url"], "topic": pending["topic"], "fetched": str(date.today()),
                      "mode": pending.get("mode", legal_mode)}, 3000)
            st.success(f"Saved {len(pending['items'])} decisions to Qdrant Cloud.")

def calculator():
    cfg = CALC_UI[legal_mode]
    st.write(cfg["caption"])
    claim = st.radio("Claim", cfg["claims"], horizontal=True)
    table = st.data_editor(pd.DataFrame({"Date": [date(2022, 1, 1)], "Amount (₹)": [0.0]}), num_rows="dynamic",
        column_config={"Date": st.column_config.DateColumn()})
    if cfg["margin"]:
        a, b, c = st.columns(3)
        rate = a.number_input(cfg["rate"], 0.0, 30.0, 0.0, 0.05)
        margin = b.number_input("Margin %", 0.0, 10.0, 2.0)
        end = c.date_input("Calculate up to", date.today())
        applied_rate = rate + margin
    else:
        a, b = st.columns(2)
        rate = a.number_input(cfg["rate"], 0.0, 100.0, 0.0, 0.5)
        end = b.date_input("Calculate up to", date.today())
        applied_rate = rate
    floor = st.date_input(cfg["floor"], date(2024, 1, 1)) if claim == cfg["claims"][0] else None
    excl = st.date_input("Period to exclude, if any (from and to)", value=())
    if st.button("Calculate interest"):
        pays = [(pd.to_datetime(r["Date"]).date(), float(r["Amount (₹)"])) for _, r in table.dropna().iterrows()]
        if not rate or not any(x for _, x in pays):
            st.warning(cfg["warning"])
        else:
            rows = interest(pays, applied_rate, end, floor, tuple(excl) if len(excl) == 2 else None)
            total = sum(r["Interest"] for r in rows)
            paid = sum(r["Amount"] for r in rows)
            st.session_state.calc = (f"{claim}: paid Rs {paid:,.2f}, interest Rs {total:,.2f} at {applied_rate}% "
                                     f"simple up to {end}, start date {floor}, excluded {excl}")
            st.session_state.rows = rows
    if "rows" in st.session_state:
        st.dataframe(pd.DataFrame(st.session_state.rows), hide_index=True)
        st.info(st.session_state.calc)
        if st.button("Have agents review this claim"):
            with st.spinner("Agents are reviewing..."):
                try:
                    st.markdown(agents.review_claim(st.session_state.calc, st.session_state.rows, model,
                                                    legal_mode=legal_mode))
                except Exception as e:
                    st.error(f"Review failed: {e}")


st.navigation([st.Page(consult, title="Consult"), st.Page(persona_page, title="Persona studio"),
               st.Page(news_page, title="News"), st.Page(calculator, title="Interest calculator")]).run()
