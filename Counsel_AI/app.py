import os
from datetime import date
import pandas as pd
import streamlit as st
from calc import interest
from core import col, find, read_file, save, to_docx
import agents
from prompts import MODES

st.set_page_config(page_title="AI Legal Counsellor", page_icon="⚖️", layout="wide")

def personas():
    r = col("personas").get()
    return {m["name"]: d for d, m in zip(r["documents"], r["metadatas"])}

with st.sidebar:
    uploads = st.file_uploader("Documents to analyse", type=["pdf", "docx", "txt"], accept_multiple_files=True)
    model = st.selectbox("Model", ["deepseek-v4-pro", "deepseek-flash"])
if not os.getenv("DEEPSEEK_API_KEY"):
    st.error("Set DEEPSEEK_API_KEY in .env or in the app's Secrets."); st.stop()

def consult():
    st.title("Consult")
    st.caption("AI-generated guidance, not legal advice. Verify before you act or file.")
    saved = personas()
    mode = st.radio("Task", list(MODES), horizontal=True)
    chosen = st.multiselect("Personas (each gives its own analysis)", list(saved))
    matter = st.text_input("Matter name", "My matter")
    facts = st.text_area("Facts, dates and your role")
    with st.expander("Case file and verified sources"):
        labels = ["Project and MahaRERA number", "Promoter or lender", "Your role", "Agreement possession date",
                  "Registered completion date and extensions", "Construction and OC status"]
        case = {x: st.text_input(x) for x in labels}
        sources = st.text_area("VERIFIED SOURCES: paste order or circular text you have checked")
    use_news = st.checkbox("Use saved news decisions", True)
    use_past = st.checkbox("Use earlier advice on this matter", False)
    q = st.chat_input("Ask about the uploaded documents")
    history = st.session_state.setdefault("history", {}).setdefault(matter, [])
    for who, text in history:
        st.chat_message(who).markdown(text)
    if not q:
        if history:
            st.download_button("Download last answer as Word", to_docx(history[-1][1]), "advice.docx")
        return
    doc = "\n\n".join(f"FILE: {f.name}\n{read_file(f)}" for f in uploads or [])
    news = "\n".join(d for d, _ in find("news", q, 6)) if use_news else ""
    past = "\n".join(d for d, _ in find("advice", q, 3, {"matter": matter})) if use_past else ""
    details = "\n".join(f"{k}: {v}" for k, v in case.items() if v)
    context = (f"{details}\nFacts: {facts}\nCalculator: {st.session_state.get('calc', 'not run')}\n"
               f"<VERIFIED SOURCES>\n{sources}\n</VERIFIED SOURCES>\n<NEWS>\n{news}\n</NEWS>\n"
               f"<PRIOR ADVICE>\n{past}\n</PRIOR ADVICE>\nConversation so far: {history[-4:]}")
    st.chat_message("user").markdown(q)
    try:
        people = {n: (saved[n], "\n---\n".join(d for d, _ in find("cases", q, 5, {"persona": n}))) for n in chosen}
        with st.status("Agents at work", expanded=True) as status:
            answers, notes = agents.consult(q, context, doc, MODES[mode], people, model, status.write)
            status.update(label="Done", state="complete", expanded=False)
    except Exception as e:
        st.error(f"The agents could not finish: {e}"); return
    answer = "\n\n".join(f"### {title}\n{text}" for title, text in answers)
    st.chat_message("assistant").markdown(answer)
    with st.expander("What each specialist found"):
        st.markdown(agents.merge(notes))
    history.extend([("user", q), ("assistant", answer)])
    meta = {"matter": matter, "date": str(date.today())}
    save("advice", answer, {**meta, "kind": "advice"})
    save("advice", f"Question: {q}\nFacts: {facts}\nNews used: {news}", {**meta, "kind": "context"})

def persona_page():
    st.title("Persona studio")
    st.write("Upload one lawyer's case files. The app profiles their reasoning; the model itself is not retrained.")
    name = st.text_input("Persona name")
    files = st.file_uploader("Case files", type=["pdf", "docx", "txt"], accept_multiple_files=True, key="cases")
    if st.button("Analyse case files") and name and files:
        texts = {f.name: read_file(f) for f in files}
        if any(len(t) > 80_000 for t in texts.values()):
            st.warning("Only the first 80,000 characters of each long file are profiled.")
        with st.spinner(f"{len(texts) * 3} analyst agents are working in parallel..."):
            try:
                st.session_state.draft = (name, agents.build_persona(name, texts, model), texts)
            except Exception as e:
                st.error(f"Persona analysis failed: {e}")
    if "draft" in st.session_state:
        who, profile, texts = st.session_state.draft
        profile = st.text_area(f"Profile of {who} (edit before saving)", profile, height=400)
        if st.button("Save persona"):
            col("cases").delete(where={"persona": who})
            for fname, text in texts.items():
                save("cases", text, {"persona": who, "file": fname})
            col("personas").upsert(ids=[who], documents=[profile], metadatas=[{"name": who}])
            del st.session_state.draft
            st.success(f"Saved {who}. Select it on the Consult page.")
    for who, profile in personas().items():
        with st.expander(who):
            st.markdown(profile)
            if st.button("Delete persona", key=who):
                col("personas").delete(ids=[who]); col("cases").delete(where={"persona": who}); st.rerun()

def news_page():
    st.title("News and judicial outcomes")
    topic = st.text_input("Topic (no personal names or account details)", "MahaRERA delayed possession refund")
    if st.button("Fetch latest news"):
        if not os.getenv("TAVILY_API_KEY"):
            st.error("Set TAVILY_API_KEY."); return
        with st.spinner("Searching and extracting decisions..."):
            try:
                count, items, brief = agents.research_news(topic, model)
            except Exception as e:
                st.error(f"News fetch failed: {e}"); return
        st.info(f"{count} articles found, {len(items)} report a decision. Saved for use in Consult.")
        st.markdown(brief)
        for i in sorted(items, key=lambda x: str(x["published"]), reverse=True):
            st.subheader(i["title"])
            st.write(f"{i.get('court')} {i.get('decision_date')}: {i.get('outcome')}")
            st.markdown(f"[Read the source]({i['url']})")

def calculator():
    st.write("Enter each payment, then the rate that applies (in Maharashtra, usually SBI highest MCLR + 2%).")
    claim = st.radio("Claim", ["Delay interest (keeping the flat)", "Refund with interest"], horizontal=True)
    table = st.data_editor(pd.DataFrame({"Date": [date(2022, 1, 1)], "Amount (₹)": [0.0]}), num_rows="dynamic",
        column_config={"Date": st.column_config.DateColumn()})
    a, b, c = st.columns(3)
    mclr = a.number_input("SBI highest MCLR % (check sbi.co.in)", 0.0, 30.0, 0.0, 0.05)
    margin = b.number_input("Margin %", 0.0, 10.0, 2.0)
    end = c.date_input("Calculate up to", date.today())
    floor = st.date_input("Promised possession date", date(2024, 1, 1)) if claim.startswith("Delay") else None
    excl = st.date_input("Period to exclude, if any (from and to)", value=())
    if st.button("Calculate interest"):
        pays = [(pd.to_datetime(r["Date"]).date(), float(r["Amount (₹)"])) for _, r in table.dropna().iterrows()]
        if not mclr or not any(x for _, x in pays):
            st.warning("Enter the MCLR and at least one payment amount.")
        else:
            rows = interest(pays, mclr + margin, end, floor, tuple(excl) if len(excl) == 2 else None)
            total = sum(r["Interest"] for r in rows)
            paid = sum(r["Amount"] for r in rows)
            st.session_state.calc = (f"{claim}: paid Rs {paid:,.2f}, interest Rs {total:,.2f} at {mclr+margin}% "
                                     f"simple up to {end}, possession date {floor}, excluded {excl}")
            st.session_state.rows = rows
    if "rows" in st.session_state:
        st.dataframe(pd.DataFrame(st.session_state.rows), hide_index=True)
        st.info(st.session_state.calc)
        if st.button("Have agents review this claim"):
            with st.spinner("Agents are reviewing..."):
                try:
                    st.markdown(agents.review_claim(st.session_state.calc, st.session_state.rows, model))
                except Exception as e:
                    st.error(f"Review failed: {e}")


st.navigation([st.Page(consult, title="Consult"), st.Page(persona_page, title="Persona studio"),
               st.Page(news_page, title="News"), st.Page(calculator, title="Interest calculator")]).run()
