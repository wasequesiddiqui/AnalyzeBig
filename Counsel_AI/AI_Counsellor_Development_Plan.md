# AI Legal Counsellor: Features and Development Plan

## 1. Goal

A Streamlit app using DeepSeek. The user uploads a document in the sidebar and asks for legal advice on it. Answers point to the clauses relied on, and say when something is missing or unverified.

**User:** personal use by the owner only.
**First scope:** two modules, RERA/MahaRERA and Banking and Financial Settlement. Other areas of law are flagged, not analysed in depth.

**Jurisdiction:** Maharashtra now; other Indian states later.
**Hosting:** Streamlit Community Cloud.

## 2. User flow

1. Upload one or more documents in the sidebar.
2. The app extracts the text and shows the file name, page count and any unreadable pages.
3. The app suggests the document type and key facts (parties, project, dates, amounts). The user confirms or corrects them.
4. The user chooses their role and asks a question in the chat.
5. The answer gives: short conclusion, relevant clauses with page numbers, legal basis, risks, next steps and missing facts.
6. The user asks follow-ups or downloads the advice or a draft as Word.

## 3. Features

### Must have (version 1)

| Feature | Done when |
|---|---|
| Sidebar upload (PDF, DOCX, TXT) | Files stay available across chat turns until removed |
| Text extraction | Unreadable or scanned pages are reported, never silently skipped |
| Chat grounded in the document | Each claim about the document cites a page or clause |
| "Not in the document" handling | The app says so instead of guessing |
| Quick actions: summarise, find risky clauses, check possession and delay terms | Each runs in one click |
| Role selector | Advice reflects the chosen side |
| Interest calculator | User enters the rate; results match hand-worked cases |
| Draft notices and complaints | Unknown facts appear as placeholders |
| Word download | Draft opens cleanly in Word |
| Masking | On by default before text is sent to DeepSeek |

### Should have (version 2)

- OCR for scanned agreements, including Marathi and Hindi.
- Searchable library of the Act, Maharashtra Rules, circulars and checked orders.
- Comparison of two documents, such as an allotment letter and the agreement for sale.
- Timeline of payments, possession dates and extensions.

### Later

- Saved matters.
- Other states, one rule pack at a time.
- MahaRERA project record lookup, if a permitted data source is available.
- Full specialist agents for civil, criminal, arbitration, cyber and insolvency issues.

## 4. Banking and Financial Settlement module

### Legal coverage

- **Statutes:** Banking Regulation Act 1949, RBI Act 1934, Negotiable Instruments Act 1881, Payment and Settlement Systems Act 2007, SARFAESI Act 2002, Recovery of Debts and Bankruptcy Act 1993, IBC 2016, PMLA 2002, Consumer Protection Act 2019, Contract Act 1872, digital banking and payment laws.
- **RBI rules:** Master Directions and circulars, matched to the lender type and date. For commercial banks, compromise settlements fall under the Resolution of Stressed Assets Directions, 2025.
- **Ombudsman:** the Integrated Ombudsman Scheme, 2026 replaced the 2021 scheme on 1 July 2026. Complaints received before that date stay under the 2021 scheme.

### Disputes covered

- Accounts, unauthorised transactions, internet, mobile, UPI and card disputes or fraud.
- Loan agreements, personal, home, business and commercial loans, default and NPA, interest and charges, restructuring.
- CIBIL and credit information, bank guarantees, letters of credit, cheque dishonour (Section 138), mis-selling and deficient service.

### Recovery and enforcement

SARFAESI Section 13(2) notices and 13(4) measures; DRT and DRAT; recovery certificates, execution and civil suits; IBC and personal guarantors; corporate debtor and secured or unsecured creditor rights; attachment, possession and auction; remedies against unlawful recovery practices.

### Settlement options

One-time settlement (OTS), full and final settlement, compromise, negotiated settlement, restructuring or rescheduling, interest or penal interest waiver, principal reduction where permitted, card, secured, unsecured, business and guarantee liabilities, mediation and arbitration, pre-litigation, court-referred and Lok Adalat, and insolvency resolution.

Each proposal is assessed on: principal, interest, penal and other charges, recovery costs, security, guarantees, borrower's finances, lender's recovery position, RBI rules and lender policy, pending cases, credit report effect, tax, and litigation versus settlement.

### Settlement analysis engine

| Feature | Done when |
|---|---|
| Statement import (PDF, CSV, Excel) | User confirms extracted transactions and totals reconcile |
| Outstanding principal and interest | Matches hand-worked schedules |
| Possibly incorrect charges | Each flag cites the loan term or rule, and is marked for checking |
| OTS, restructuring and repayment comparison | Shows total paid, savings, exposure and present value side by side |
| Instalment settlement plans | Shows schedule and effect of a missed payment |
| Risk and enforceability review | Covers default clause, security release, guarantees and case closure |
| Negotiation strategy | Every figure traces to a calculation |

Outputs label each item as **calculation**, **contract term**, **regulatory requirement** or **lender's discretion**. The app never assumes a borrower has a right to an OTS or a waiver.

### Drafting

Settlement and OTS proposals, full and final settlement agreements, debt acknowledgements, restructuring, No-Dues, NOC and loan closure letters, bank guarantee letters, recovery notice replies, SARFAESI objections, DRT applications and appeals, Section 138 notices and replies, compromise deeds, payment schedules, repayment undertakings and mutual releases. Each states payment duties, deadlines, default consequences, release of security and guarantees, and closure of proceedings.

Before a debt acknowledgement or undertaking is drafted, warn that it can extend limitation or admit liability.

### Combined analysis

A router picks every module that applies and returns **one consolidated assessment**, resolving conflicts between them. Overlaps: UPI fraud (cyber), cheque dishonour (criminal), recovery and possession (civil), loan clauses (arbitration), corporate restructuring (arbitration, civil, insolvency).

### Deliverables

Dispute summary; statutes; RBI requirements; liability analysis; recovery status; remedies; settlement feasibility; comparison of options; negotiation strategy; draft documents; litigation risks; next steps. Legal points cite verified provisions, directions and precedents.

## 5. Architecture

```
Sidebar upload → extract text (keep page numbers) → mask identifiers
      → route to RERA and/or Banking → split by clause → find relevant passages
      → prompt (rules + passages + legal sources + question)
      → DeepSeek → check citations → answer
```

| Layer | Choice |
|---|---|
| Interface | Streamlit (`st.sidebar`, `st.file_uploader`, `st.chat_input`) |
| Model | `deepseek-v4-pro` for analysis, `deepseek-flash` for summaries and fact extraction |
| Extraction | `pypdf`, `python-docx`; OCR tool in version 2 |
| Retrieval | Full text for short documents; hybrid dense + BM25 search in Qdrant Cloud for long ones and the legal library |
| Storage | Session only in version 1; an external encrypted store if saved matters are added |
| Hosting | Streamlit Community Cloud, private app, key in Secrets |

Suggested files: `app.py`, `ingest.py`, `retrieve.py`, `llm.py`, `prompts.py`, `router.py`, `calc.py`, `settlement.py`, `export.py`, `tests/`.

## 6. Development phases

| Phase | Work | Exit check |
|---|---|---|
| 1. Sidebar and ingestion | Move upload to the sidebar, keep page numbers, handle bad files | Sample files load with correct page references |
| 2. Grounded advice | Document chat, structured answers, "not found" handling | Test questions answered with correct clauses |
| 3. Actions and drafting | Quick actions, calculator, drafts, Word export | An advocate reviews sample outputs |
| 4. Banking module | Router, banking prompts, statement import, settlement engine, drafts | Sample loan cases reconcile and pass advocate review |
| 5. Legal library | Collect official texts, record source and date, add retrieval | Every cited provision traces to a stored source |
| 6. Deployment | Private GitHub repository, secrets, private app | Only your account can open it; no key or document in the repository |

See section 12 for what is built today.

## 7. Testing

- Build a set of anonymised agreements with advocate-approved answers.
- Measure: correct clause found, false citations, missed risks, correct "not in the document" replies.
- Test scanned, very long, password-protected and empty files.
- Include a document containing hidden instructions, and confirm the app ignores them.
- Test settlement maths against hand-worked loans, including part payments and missed instalments.
- Rerun the set after any model or prompt change.

## 8. Risks and safeguards

| Risk | Safeguard |
|---|---|
| Invented case law | Cite only stored or pasted sources; mark the rest "verify" |
| Outdated law or rates | Date every source; user confirms the current rate |
| Confidential data sent to a third party | Consent, masking, check DeepSeek's data terms |
| Others' personal data in documents | Mask before sending; do not commit documents to GitHub |
| Bank statements expose account details | Mask account and card numbers before sending |
| Missed SARFAESI, DRT or cheque notice deadline | Extract notice dates and show deadlines first, marked for checking |
| Advice treated as final | Clear disclaimer; advocate review before filing |

## 9. Hosting on Community Cloud

- Make the app private. One private app is allowed per workspace.
- Locally, keep `DEEPSEEK_API_KEY` in `.env` (loaded with `python-dotenv`). On Community Cloud, add it in the app's Secrets. Keep `.env` in `.gitignore`.
- Do not rely on local files: keep checked legal texts in the repository and treat uploads as temporary.
- Memory is limited (about 690 MB guaranteed, 2.7 GB maximum), so avoid large local embedding models.
- The app sleeps after 12 hours without traffic; wake it from the sleep page.
- Pin versions in `requirements.txt`.

## 10. Adding other states later

- Keep each state's rules, authority names, rate margin, forms and sources in `states/<state>/`.
- Tag every stored source with state and effective date; search central law plus the selected state only.
- Add a state only after its test questions pass. Never apply Maharashtra rules to another state.

## 11. News, memory and personas

- Tavily news search; DeepSeek extracts reported decisions into Qdrant Cloud for retrieval. Press reports are leads to check against the judgment, not precedent.
- Advice and context saved in Qdrant Cloud by matter.
- Persona studio: profile a lawyer's reasoning from case files, save it, and apply one or more personas to uploaded documents. The model is not retrained.
- Next: fetch official judgment texts, score persona answers against held-out case files, add OCR.

## 12. Current build: contents of rera-counsel.zip

This section describes the code as it is. Sections 1 to 11 are the plan and include items not yet built.

### Files

| File | Contents |
|---|---|
| `app.py` | Sidebar, four pages, consultation flow |
| `agents.py` | CrewAI agents and parallel flows |
| `core.py` | Masking, file reading, Word export; storage calls passed to `qdrant_store` |
| `qdrant_store.py` | Qdrant Cloud connection, collection and payload index setup, hybrid dense + BM25 search |
| `prompts.py` | Legal rules, four task modes, persona and news prompts |
| `calc.py` | Simple interest per instalment, with a self-test |
| `tests/test_qdrant_connection.py` | Offline connection/setup/search tests; live read-only and round-trip checks |
| `quadrant_settings.txt` | The Qdrant collection settings and payload indexes in use |
| `requirements.txt` | streamlit, openai, pypdf, python-docx, pandas, python-dotenv, crewai, qdrant-client, tavily-python |
| `.env.example` | DeepSeek, Tavily and Qdrant Cloud keys |
| `.gitignore` | Excludes `.env`, secrets and cache |
| `.streamlit/config.toml` | Maroon accent, serif font |
| `README.md` | Setup, deployment and storage notes |

### Sidebar

- Upload several PDF, DOCX or TXT documents.
- Choose `deepseek-v4-pro` or `deepseek-flash`.

### Consult page

- Tasks: case assessment, document review, drafting, ask a question.
- Matter name, facts box and chat, with history kept per matter for the session.
- Optional use of saved news decisions (on) and earlier advice on the matter (off).
- Select one or more personas; each gives a separate, labelled analysis.
- PDF page markers, a note for pages with no text, and a parallel reading of long documents.
- Uses the latest interest calculation.
- Saves advice and context to Qdrant Cloud; downloads the last answer as Word.

### Persona studio

- Upload case files and name the persona.
- Each file is digested (first 80,000 characters), then combined into a reasoning profile.
- Edit, save, view or delete personas. Saved case excerpts are retrieved during consultations.

### News page

- Tavily news search over the past year, up to 15 results.
- DeepSeek extracts court, date, issue, outcome and reasoning; decisions are saved and listed with source links.

### Interest calculator page

- Delay interest or refund with interest, several payments, user-entered MCLR and margin, optional excluded period.

### Storage and safeguards

- Storage: one Qdrant Cloud collection, `legal_council_decision_repo`, with dense `sentence-transformers/all-MiniLM-L6-v2` (384-d) and sparse `Qdrant/bm25` vectors from Qdrant Cloud Inference, fused with RRF. The logical stores `advice`, `news`, `personas` and `cases` are separated by the payload field `store`; `store`, `kind`, `matter`, `persona`, `mode`, `url` and `date` carry keyword payload indexes because strict mode is on.
- PAN, Aadhaar, card, account and phone numbers and emails are masked in text sent to DeepSeek and in chunked storage. Links are left intact. Names and addresses are not masked, and saved persona profiles are not masked before storage.
- Prompt rules: no invented citations, news is not precedent, personas are simulations, outcomes are never guaranteed.

### Multi-agent flows (CrewAI, `agents.py`)

| Area | Parallel agents | Combined by |
|---|---|---|
| Long documents | One reader per section (up to 12) | Passed to specialists |
| Consultation | Planner picks 3 to 6 specialists | Lead counsel, then quality reviewer |
| Several personas | Lead and reviewer per persona | Senior moderator |
| Persona studio | Reasoning, strategy and drafting analysts per file | Profiler, then critic |
| News | Three searches, one extractor per 5 articles | Briefing editor |
| Calculator review | Statutory analyst and opposing counsel | Claim reviewer |

Arithmetic, masking, storage and export stay as ordinary code. The case file fields and "Verified sources" box are back. Masking is always on and answers are not streamed.

### Not yet built

OCR, legal text library, official judgment retrieval, banking statement import and settlement engine, automatic module routing, quick-action buttons, document comparison and other states.

### Testing so far

CrewAI consultation with two personas against a fake DeepSeek server (agents ran in parallel), and the app's consult page. Qdrant Cloud connection, collection settings, hybrid search and a save/find/delete round-trip are tested against the live cluster on a temporary collection. Not tested: live DeepSeek or Tavily, persona studio, news page, deployment.
