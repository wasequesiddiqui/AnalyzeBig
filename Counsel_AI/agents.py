"""CrewAI agents: split a task, run the parts in parallel, merge the results."""
import json, os
from concurrent.futures import ThreadPoolExecutor
from datetime import date
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
from core import redact, save  # first: core patches SQLite before CrewAI loads Chroma
from crewai import LLM, Agent, Crew, Task
from tavily import TavilyClient
from prompts import DIGEST, NEWS, PROFILE, SYSTEM

ROSTER = {
    "Facts and documents analyst": "Establish parties, dates, money, clauses (with page numbers) and missing facts.",
    "RERA specialist": "Analyse RERA and MahaRERA rights, obligations, remedies and forum.",
    "Banking and settlement specialist": "Analyse banking, recovery and settlement issues.",
    "Civil and contract specialist": "Analyse contract, property, society and limitation issues.",
    "Criminal and cyber specialist": "Analyse fraud, forgery, cheque dishonour and cyber issues.",
    "Arbitration and forum specialist": "Analyse arbitration clauses, jurisdiction and parallel remedies.",
    "Opposing counsel": "Attack the user's position: weaknesses, defences and evidence gaps.",
    "News and precedent analyst": "Weigh the supplied news and sources. Press reports are not precedent.",
}

def run(role, prompt, model, system=SYSTEM):
    llm = LLM(model=model, provider="openai", base_url="https://api.deepseek.com",
              api_key=os.getenv("DEEPSEEK_API_KEY"), timeout=600)
    agent = Agent(role=role, goal=f"Do the {role} part of the work accurately", backstory=redact(system),
                  llm=llm, allow_delegation=False, verbose=False)
    task = Task(description=redact(prompt), expected_output="A precise result that states uncertainty.", agent=agent)
    return Crew(agents=[agent], tasks=[task], verbose=False).kickoff().raw

def parallel(jobs, model, system=SYSTEM):
    """jobs: [(role, prompt)] -> [(role, output)]. A failed agent is reported, not hidden."""
    def one(job):
        try:
            return job[0], run(*job, model, system)
        except Exception as e:
            return job[0], f"AGENT FAILED: {e}"
    with ThreadPoolExecutor(max_workers=6) as pool:
        out = list(pool.map(one, jobs))
    if out and all(o.startswith("AGENT FAILED") for _, o in out):
        raise RuntimeError(out[0][1])
    return out

def merge(parts):
    return "\n\n".join(f"## {role}\n{text}" for role, text in parts)

def as_json(text):
    return json.loads(text[text.index("{"):text.rindex("}") + 1])

def shrink(doc, question, model, log):
    """Long documents: parallel readers cover separate sections."""
    if len(doc) <= 60_000:
        return doc
    parts = [doc[i:i + 50_000] for i in range(0, len(doc), 50_000)]
    if len(parts) > 12:
        log(f"Only the first 12 of {len(parts)} document sections are read.")
    log(f"{len(parts[:12])} reader agents are working through the documents")
    jobs = [(f"Reader of section {n}", f"Question: {question}\nExtract relevant facts and quote relevant clauses "
             f"with file and page. Also list risky clauses.\n<DOCUMENT>\n{p}\n</DOCUMENT>") for n, p in enumerate(parts[:12], 1)]
    return merge(parallel(jobs, model))

def plan(question, context, model):
    try:
        text = run("Case planner", f"Split this matter into 3 to 6 independent subtasks. Choose roles only from "
                   f"{list(ROSTER)}. Return JSON {{\"tasks\":[{{\"role\":\"\",\"task\":\"\"}}]}}\n"
                   f"Question: {question}\n{context[:15000]}", model)
        tasks = {t["role"]: t["task"] for t in as_json(text)["tasks"] if t["role"] in ROSTER}
        if len(tasks) >= 2:
            return tasks
    except (ValueError, KeyError, TypeError):
        pass
    return {r: ROSTER[r] for r in ["Facts and documents analyst", "RERA specialist",
                                   "Banking and settlement specialist", "Opposing counsel"]}

def consult(question, context, doc, mode, personas, model, log):
    """personas: {name: (profile, past case excerpts)}. Returns (answers, specialist notes)."""
    context += f"\nToday: {date.today()}\n<DOCUMENT>\n{shrink(doc, question, model, log)}\n</DOCUMENT>"
    log("Planner is splitting the matter")
    tasks = plan(question, context, model)
    log("Working in parallel: " + ", ".join(tasks))
    notes = parallel([(r, f"Your subtask: {t} {ROSTER[r]}\nQuestion: {question}\n{context}") for r, t in tasks.items()], model)

    def finish(name):
        style = ""
        if name:
            profile, examples = personas[name]
            style = (f"Reason in the style of this simulated persona; never claim to be the lawyer. Excerpts show "
                     f"method only, not law or facts here.\n{profile}\n{examples}\n")
        draft = run("Lead counsel", f"{style}Task: {mode}\nCombine the specialist notes into one answer, resolve "
                    f"conflicts and say if any agent failed.\nQuestion: {question}\n{context}\n{merge(notes)}", model)
        return run("Legal quality reviewer", f"Check the draft against the material. Remove unsupported facts and "
                   f"citations, fix calculations that differ from the calculator, flag what needs verification. "
                   f"Return only the corrected full answer.\nDRAFT:\n{draft}\nMATERIAL:\n{context}\n{merge(notes)}", model)

    log("Lead counsel and reviewer are combining the results")
    names = list(personas) or [None]
    with ThreadPoolExecutor(max_workers=4) as pool:
        texts = list(pool.map(finish, names))
    answers = [(f"Simulated persona: {n}" if n else "Analysis", t) for n, t in zip(names, texts)]
    if len(answers) > 1:
        log("Comparing the personas")
        answers.append(("Combined view", run("Senior moderator", "Compare these analyses: agreement, disagreement, "
                        f"and one recommended course with reasons.\n{merge(answers)}", model)))
    return answers, notes

LENSES = {"reasoning analyst": "Focus on issue framing and logical steps.",
          "strategy analyst": "Focus on strategy, evidence and handling of the other side.",
          "drafting analyst": "Focus on structure, language and use of authority."}

def build_persona(name, texts, model):
    jobs = [(f"{lens} for {f}", f"{DIGEST}\n{focus}\nLawyer: {name}\n<CASE FILE>\n{t[:80_000]}\n</CASE FILE>")
            for f, t in texts.items() for lens, focus in LENSES.items()]
    digests = merge(parallel(jobs, model))
    draft = run("Persona profiler", f"{PROFILE}\n{digests}", model)
    return run("Persona critic", "Remove traits the digests do not support and mark one-off traits. Return only "
               f"the corrected profile.\nPROFILE:\n{draft}\nDIGESTS:\n{digests}", model)

def research_news(topic, model):
    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    def search(angle):
        return client.search(query=f"{redact(topic)} India {angle}", topic="news", time_range="year",
                             max_results=10, include_raw_content=True)["results"]
    with ThreadPoolExecutor(max_workers=3) as pool:
        found = pool.map(search, ["RERA tribunal order", "High Court judgment", "Supreme Court judgment"])
    unique = {r["url"]: r for batch in found for r in batch}
    top = sorted(unique.values(), key=lambda r: r.get("score", 0), reverse=True)[:15]
    articles = [{"url": r["url"], "title": r["title"], "published": r.get("published_date") or "",
                 "text": (r.get("raw_content") or r.get("content") or "")[:4000]} for r in top]
    jobs = [(f"Decision extractor {n // 5 + 1}", "Return json.\n" + json.dumps(articles[n:n + 5]))
            for n in range(0, len(articles), 5)]
    by_url, items = {a["url"]: a for a in articles}, []
    for _, text in parallel(jobs, model, NEWS) if jobs else []:
        try:
            for i in as_json(text)["items"]:
                if i.get("url") in by_url:
                    items.append({**i, "title": by_url[i["url"]]["title"], "published": by_url[i["url"]]["published"]})
        except (ValueError, KeyError, TypeError, AttributeError):
            pass  # unreadable batch; the count shown to the user reflects it
    for i in items:
        save("news", json.dumps(i, ensure_ascii=False), {"url": i["url"], "topic": topic, "fetched": str(date.today())}, 3000)
    brief = run("News briefing editor", "Summarise the trend in these press-reported decisions, with links. "
                f"They are unverified.\n{json.dumps(items)}", model) if items else ""
    return len(articles), items, brief

def review_claim(summary, rows, model):
    data = f"{summary}\nInstalments: {rows}\nThe arithmetic is done; do not recalculate."
    notes = parallel([("Statutory basis analyst", f"Is the rate, start date and claim type legally right?\n{data}"),
                      ("Opposing counsel", f"How could this claim be disputed or reduced?\n{data}")], model)
    return run("Claim reviewer", f"Merge into a short assessment with points to verify.\n{data}\n{merge(notes)}", model)
