# =============================================================================
# data_app.py - CSV data-science agent (LangChain tool-calling agent)
# =============================================================================
# WHAT THIS SCRIPT DOES
#   It runs an interactive chat loop in your terminal. You ask questions about
#   CSV files sitting in a data directory, and a watsonx (IBM foundation model)
#   chat model decides which Python tools to call, one at a time, until it can
#   answer. The tools are ordinary pandas / scikit-learn functions that have
#   been wrapped with LangChain's @tool decorator so the model can "see" them.
#
#   The tools can:
#     - list the CSV files on disk
#     - read those CSVs into memory (and cache them)
#     - describe their schema (columns, dtypes, shape)
#     - run small, safe inspection methods (head / describe / corr / ...)
#     - train a quick random-forest classifier or regressor and report metrics
#
# WHY A "STRUCTURED CHAT" AGENT
#   The pinned langchain-ibm version only supports native OpenAI-style tool
#   calling for one legacy model. So instead of letting the model emit real
#   tool-call objects, we use the ReAct-style structured-chat agent: the model
#   writes a JSON blob such as {"action": "...", "action_input": ...} as plain
#   text, LangChain parses it and runs the matching tool. This works with any
#   watsonx chat model and supports tools with several arguments.
#
# SETUP
#   1. Create a .env file next to this script:
#          WATSONX_APIKEY=...                                  # IBM Cloud API key
#          WATSONX_PROJECT_ID=...                              # watsonx.ai project GUID
#          WATSONX_URL=https://us-south.ml.cloud.ibm.com        # use your region's URL
#          WATSONX_MODEL_ID=meta-llama/llama-3-3-70b-instruct   # optional
#          DATA_DIR=.                                           # optional, see below
#   2. pip install -r requirements.txt
#   3. python data_app.py
# =============================================================================

# --- Standard library -------------------------------------------------------
import glob   # used to find *.csv files inside DATA_DIR
import io     # used to capture DataFrame.info() output, which only writes to a stream
import os     # environment variables, path joins, directory creation
from typing import Any, Callable, Dict, List  # type hints for readability

# --- Third-party libraries --------------------------------------------------
import pandas as pd          # data loading, inspection and preprocessing
import requests              # plain HTTP download for the sample datasets
from dotenv import load_dotenv  # reads the .env file into os.environ

# --- LangChain: agent plumbing ---------------------------------------------
from langchain.agents import AgentExecutor, create_structured_chat_agent
from langchain_core.callbacks import BaseCallbackHandler   # base class for our logger
from langchain_core.messages import AIMessage, HumanMessage  # chat history entries
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ibm import ChatWatsonx                       # watsonx chat model wrapper
from langchain_core.tools import tool                       # turns a function into a tool

# --- scikit-learn: the "evaluate" tools ------------------------------------
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------
# load_dotenv() is called BEFORE any os.getenv() below, so values from the .env
# file are already in os.environ when we read them. If a variable is defined in
# both the real environment and .env, the real environment wins by default.
load_dotenv()

# DATA_DIR: the folder the tools search for CSV files in, and where the sample
# datasets are downloaded. abspath() makes it absolute so the value does not
# depend on the current working directory later in the program.
DATA_DIR = os.path.abspath(os.getenv("DATA_DIR", "."))

# MODEL_ID: which watsonx foundation model to talk to. The default is a
# 70B Llama 3.3 instruct model, which is good at following the JSON action
# format this agent relies on.
MODEL_ID = os.getenv("WATSONX_MODEL_ID", "meta-llama/llama-3-3-70b-instruct")

# MAX_OUTPUT_CHARS: hard cap on how many characters a tool may return to the
# model. Tool output is fed back into the prompt, so an unbounded DataFrame
# dump (e.g. describe() on 500 columns) would waste tokens, cost money and
# eventually blow the context window. _truncate() enforces this limit.
MAX_OUTPUT_CHARS = 4000

# DATASET_URLS: the two demo CSVs, downloaded on startup if missing.
#   * regression-dataset.csv    -> numeric target, used with evaluate_regression_dataset
#   * classification-dataset.csv -> categorical target, used with evaluate_classification_dataset
# The dict maps the LOCAL file name to the remote URL so download_datasets() can
# loop over both without special-casing.
DATASET_URLS = {
    "regression-dataset.csv": "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/N0CceRlquaf9q85PK759WQ/regression-dataset.csv",
    "classification-dataset.csv": "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/7J73m6Nsz-vmojwab91gMA/classification-dataset.csv",
}

# DATAFRAME_CACHE: process-wide in-memory cache of loaded CSVs.
#   key   -> the bare file name (basename), e.g. "regression-dataset.csv"
#   value -> the parsed pandas DataFrame
# Why cache: the agent may call several tools on the same file within one turn.
# Re-reading and re-parsing the CSV every time would be slow and pointless, so
# the first read wins and every later tool reuses the same DataFrame object.
# NOTE: because this is a plain module-level dict, the cache lives for the whole
# process. Edited files on disk are therefore NOT picked up until you restart.
DATAFRAME_CACHE: Dict[str, pd.DataFrame] = {}  # key: CSV file name


# -----------------------------------------------------------------------------
# DATA DOWNLOAD AND LOADING HELPERS
# -----------------------------------------------------------------------------
def download_datasets(force: bool = False) -> None:
    """Download the sample datasets into DATA_DIR, skipping files that exist.

    Args:
        force: when True, re-download even if the local file already exists.

    This runs once at startup. It never raises for a missing file name (the
    local name is fixed by DATASET_URLS), but it WILL raise on network errors
    because raise_for_status() is called deliberately: a half-downloaded or
    404 response should stop the program loudly rather than leave a corrupt
    CSV that every tool later chokes on.
    """
    # exist_ok=True: DATA_DIR might already exist (the common case) - don't fail.
    os.makedirs(DATA_DIR, exist_ok=True)

    for filename, url in DATASET_URLS.items():
        path = os.path.join(DATA_DIR, filename)

        # Idempotent startup: the usual case is "file already there", so this
        # only skips the download and says so.
        if os.path.isfile(path) and not force:
            print(f"Already present: {path}")
            continue

        # timeout=30 prevents a stalled connection from hanging the whole CLI.
        response = requests.get(url, timeout=30)
        # Turns 4xx/5xx responses into an exception instead of silently writing
        # an error page into a .csv file.
        response.raise_for_status()

        # "wb" = binary write. The CSV is written byte-for-byte, so no decoding
        # or newline translation can mangle it on Windows.
        with open(path, "wb") as f:
            f.write(response.content)
        print(f"Saved {path} ({len(response.content):,} bytes)")


def _load_dataframe(path: str) -> pd.DataFrame:
    """Return the cached DataFrame for a CSV, loading it on first use.

    The cache key is the bare file name, so 'data.csv' and './data.csv'
    refer to the same entry across every tool.

    Args:
        path: a bare file name (resolved inside DATA_DIR) or a usable path.

    Returns:
        The parsed DataFrame. Raises whatever pandas raises (e.g.
        FileNotFoundError, ParserError) so callers can present the message.

    Why the basename trick: the LLM sometimes passes "regression-dataset.csv"
    and sometimes "./regression-dataset.csv". Keying on the basename makes both
    spellings hit the same cache entry and avoids duplicate loads.
    """
    key = os.path.basename(path)

    if key not in DATAFRAME_CACHE:
        # If the caller gave a path that really exists (absolute path, or a
        # path relative to the CWD) use it as-is; otherwise assume the file
        # lives in DATA_DIR. That keeps tools forgiving about input format.
        full_path = path if os.path.isfile(path) else os.path.join(DATA_DIR, key)
        DATAFRAME_CACHE[key] = pd.read_csv(full_path)

    return DATAFRAME_CACHE[key]


def _truncate(text: str) -> str:
    """Clamp a tool result to MAX_OUTPUT_CHARS so prompts stay small.

    The suffix reports the original size, which tells the model (and you) that
    the output was cut and how much was dropped.
    """
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    return text[:MAX_OUTPUT_CHARS] + f"\n... [truncated, {len(text):,} chars total]"


def _prepare_xy(df: pd.DataFrame, target_column: str):
    """Split features/target and make features model-ready (one-hot, no NaN).

    Shared by both evaluate_* tools, so classification and regression always
    preprocess identically and differ only in the model/metrics used.

    Steps, in order:
      1. Drop rows where the target is missing - you cannot train on those.
      2. Drop "Unnamed: 0"-style columns, which are saved pandas row indices
         accidentally written to CSV. They carry no signal.
      3. pd.get_dummies() one-hot encodes every non-numeric column, because
         scikit-learn estimators only accept numeric matrices.
      4. Fill remaining NaNs: numeric gaps get the column median, anything left
         (e.g. a constant object column) gets 0, so no estimator sees NaN.

    Returns:
        (X, y) where X is a fully numeric DataFrame and y is a pandas Series.
    """
    # Step 1: remove rows whose target value is unknown.
    df = df.dropna(subset=[target_column])

    # Step 2: strip pandas' unnamed index columns (name starts with "Unnamed:").
    # The bitwise ~ on the boolean mask keeps the columns that do NOT match.
    df = df.loc[:, ~df.columns.str.startswith("Unnamed:")]  # saved row-index columns

    # Step 3: expand categoricals into 0/1 indicator columns.
    X = pd.get_dummies(df.drop(columns=[target_column]))

    # Step 4: median imputation for numeric columns, 0 for everything else.
    # Two chained fillna() calls: the first only fills numeric-only medians,
    # the second guarantees no NaN survives (e.g. all-NaN or object columns).
    X = X.fillna(X.median(numeric_only=True)).fillna(0)

    return X, df[target_column]


# -----------------------------------------------------------------------------
# TOOLS
# -----------------------------------------------------------------------------
# Each @tool function below becomes something the model can call by name.
# Two things matter for the model:
#   * the function NAME becomes the action name,
#   * the DOCSTRING is what the model reads to decide when/how to use it.
#     That is why every docstring documents args and return shape - it is
#     prompt text, not just documentation.
# Type hints also matter: LangChain converts them into the JSON schema the
# model sees, so List[str] means "pass a JSON array of strings".


@tool
def list_csv_files() -> List[str]:
    """List all CSV file names in the data directory.

    Returns:
        A sorted list of CSV file names (empty list if none are found).
    """
    # glob returns full paths, but the model (and every other tool) works with
    # bare names, so basename each hit. Sorting gives a stable, readable order.
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(DATA_DIR, "*.csv")))


@tool
def preload_datasets(paths: List[str]) -> str:
    """Load CSV files into an in-memory cache so later tools reuse them.

    Args:
        paths: CSV file names (as returned by list_csv_files) or file paths.

    Returns:
        A summary of which datasets were loaded, already cached, or failed.

    This tool exists purely for speed: an eager warm-up call means later
    inspection/evaluation tools hit the cache instead of re-parsing CSVs.
    """
    # Three buckets so the model gets actionable feedback instead of a bare
    # success/failure flag.
    loaded, cached, failed = [], [], []

    for path in paths:
        key = os.path.basename(path)

        # Already warm: report and move on, do not reload.
        if key in DATAFRAME_CACHE:
            cached.append(key)
            continue

        try:
            _load_dataframe(path)
            loaded.append(key)
        except Exception as e:
            # Catch broad on purpose: a bad path, a permission error and a
            # malformed CSV must all become a readable line in the summary
            # rather than crashing the agent loop mid-turn.
            failed.append(f"{key} ({type(e).__name__}: {e})")

    return f"Loaded: {loaded}\nAlready cached: {cached}\nFailed: {failed}"


@tool
def get_dataset_summaries(dataset_paths: List[str]) -> List[Dict[str, Any]]:
    """Return metadata (columns, dtypes, shape) for each CSV file.

    Args:
        dataset_paths: CSV file names (as returned by list_csv_files) or file paths.

    Returns:
        One summary per dataset with 'file_name', 'column_names', 'data_types'
        and 'shape' ([rows, columns]), or 'error' if the file could not be loaded.

    This is the agent's "schema discovery" step. The returned dtypes are what
    let the model judge whether a target column is classification (object /
    low-cardinality) or regression (continuous numeric).
    """
    summaries = []

    for path in dataset_paths:
        key = os.path.basename(path)

        try:
            df = _load_dataframe(path)
        except Exception as e:
            # Per-file failure is isolated: one bad CSV must not abort the
            # listing for all the others.
            summaries.append({"file_name": key, "error": f"{type(e).__name__}: {e}"})
            continue

        # Note list(df.shape) rather than the tuple: tuples serialise to JSON
        # arrays anyway, but a list makes the intent explicit and stays
        # predictable across LangChain versions.
        summaries.append(
            {
                "file_name": key,
                "column_names": df.columns.tolist(),
                "data_types": df.dtypes.astype(str).to_dict(),
                "shape": list(df.shape),
            }
        )

    return summaries


def _df_info(df: pd.DataFrame) -> str:
    """Render DataFrame.info() as a string.

    info() normally prints to stdout and returns None. Passing a StringIO
    buffer captures that text so the tool can hand it back to the model.
    """
    buf = io.StringIO()
    df.info(buf=buf)
    return buf.getvalue()


# ALLOWED_METHODS: the whitelist of inspection methods the agent may invoke.
# Why a whitelist instead of getattr(df, method)(): the model supplies the
# method name as free text, and arbitrary getattr would let a hallucinated or
# malicious string reach attributes we never intended (e.g. `to_csv`, or any
# dunder attribute). An explicit dict is both safer and self-documenting.
# Every entry is a callable taking a DataFrame and returning something str()-able.
ALLOWED_METHODS: Dict[str, Callable[[pd.DataFrame], Any]] = {
    "head": lambda df: df.head(),                          # first 5 rows
    "tail": lambda df: df.tail(),                          # last 5 rows
    "describe": lambda df: df.describe(include="all"),      # numeric AND categorical stats
    "info": _df_info,                                      # dtypes + non-null counts (as text)
    "nunique": lambda df: df.nunique(),                    # distinct values per column
    "isnull_sum": lambda df: df.isnull().sum(),            # missing values per column
    "dtypes": lambda df: df.dtypes,                        # column types
    "shape": lambda df: df.shape,                          # (rows, columns)
    "corr": lambda df: df.corr(numeric_only=True),         # numeric correlation matrix
}


@tool
def call_dataframe_method(file_name: str, method: str) -> str:
    """Run a simple inspection method on a dataset and return the result.

    Args:
        file_name: CSV file name as returned by list_csv_files.
        method: One of: head, tail, describe, info, nunique, isnull_sum,
            dtypes, shape, corr.

    Returns:
        The method output as text, or an error message.
    """
    func = ALLOWED_METHODS.get(method)

    # Unknown method: tell the model the valid options so it can self-correct
    # on the next iteration instead of retrying the same bad name.
    if func is None:
        return f"'{method}' is not supported. Choose from: {sorted(ALLOWED_METHODS)}"

    try:
        df = _load_dataframe(file_name)
    except Exception as e:
        return f"Error loading '{file_name}': {type(e).__name__}: {e}"

    try:
        # str() normalises every possible return type (DataFrame, Series,
        # tuple, str) into text the model can read; _truncate() caps the size.
        return _truncate(str(func(df)))
    except Exception as e:
        # e.g. corr() on a DataFrame with no numeric columns.
        return f"Error calling '{method}' on '{file_name}': {type(e).__name__}: {e}"


@tool
def evaluate_classification_dataset(file_name: str, target_column: str) -> Dict[str, Any]:
    """Train a random-forest classifier and report accuracy and weighted F1.

    Args:
        file_name: CSV file name as returned by list_csv_files.
        target_column: Column to predict (must be categorical / discrete).

    Returns:
        A dict with 'accuracy' and 'f1_weighted', or an 'error' message.

    Deliberately quick and deterministic: 100 trees, fixed random_state, so the
    same question asked twice gives the same numbers.
    """
    try:
        df = _load_dataframe(file_name)
    except Exception as e:
        # Returning an error dict instead of raising keeps the agent running:
        # the model sees the message and can fix its arguments.
        return {"error": f"Error loading '{file_name}': {type(e).__name__}: {e}"}

    # Validate the target early with a helpful message that includes the real
    # column list, which is usually enough for the model to correct itself.
    if target_column not in df.columns:
        return {"error": f"Target column '{target_column}' not found. Columns: {df.columns.tolist()}"}

    # Shared preprocessing: numeric X, no NaN, target as y.
    X, y = _prepare_xy(df, target_column)

    # 80/20 hold-out split. random_state=42 makes the split reproducible.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # n_jobs=-1 uses all CPU cores, which matters for 100 forests on wide data.
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Metrics:
    #   accuracy    - share of correct predictions
    #   f1_weighted - per-class F1 averaged by support, so imbalanced classes
    #                 are not flattered by plain accuracy
    # float() first because numpy scalars are not JSON-serialisable.
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "f1_weighted": round(float(f1_score(y_test, y_pred, average="weighted")), 4),
    }


@tool
def evaluate_regression_dataset(file_name: str, target_column: str) -> Dict[str, Any]:
    """Train a random-forest regressor and report R2 and mean squared error.

    Args:
        file_name: CSV file name as returned by list_csv_files.
        target_column: Column to predict (must be numeric).

    Returns:
        A dict with 'r2_score' and 'mean_squared_error', or an 'error' message.

    Mirror image of evaluate_classification_dataset; only the estimator and the
    metrics differ.
    """
    try:
        df = _load_dataframe(file_name)
    except Exception as e:
        return {"error": f"Error loading '{file_name}': {type(e).__name__}: {e}"}

    if target_column not in df.columns:
        return {"error": f"Target column '{target_column}' not found. Columns: {df.columns.tolist()}"}

    X, y = _prepare_xy(df, target_column)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Metrics:
    #   r2_score             - 1.0 is perfect, 0.0 is "as good as the mean",
    #                          negative means worse than predicting the mean
    #   mean_squared_error   - in squared target units; punishes large errors
    return {
        "r2_score": round(float(r2_score(y_test, y_pred)), 4),
        "mean_squared_error": round(float(mean_squared_error(y_test, y_pred)), 4),
    }


class ToolLogger(BaseCallbackHandler):
    """Print each tool call and a short preview of its result.

    Replaces verbose=True, whose StdOutCallbackHandler raises an
    AttributeError on some chain steps in langchain-core 0.2.x.

    LangChain fires these callbacks around every tool invocation, so this class
    is purely a transparent observer - it changes nothing the agent does.
    """

    def on_tool_start(self, serialized, input_str, **kwargs):
        """Called just before a tool runs.

        serialized is the tool's serialised definition dict and usually holds
        the name; kwargs["name"] is the fallback for versions that don't
        populate it. input_str is the raw arguments the model produced.
        """
        name = (serialized or {}).get("name") or kwargs.get("name", "tool")
        print(f"\n[tool] {name} <- {input_str}")

    def on_tool_end(self, output, **kwargs):
        """Called after a tool returns. Only the first 500 chars are printed
        so a huge DataFrame dump does not flood the terminal."""
        print(f"[result] {str(output)[:500]}")


# TOOLS: the registry handed to the agent. Order is irrelevant to behaviour -
# the model picks by name/description - but grouping read-only tools first keeps
# the generated prompt tidy.
TOOLS = [
    list_csv_files,
    preload_datasets,
    get_dataset_summaries,
    call_dataframe_method,
    evaluate_classification_dataset,
    evaluate_regression_dataset,
]


# -----------------------------------------------------------------------------
# AGENT
# -----------------------------------------------------------------------------
# The pinned langchain-ibm 0.1.12 only supports native tool calling for one
# legacy model, so this uses a structured-chat agent: the model replies with a
# JSON action and LangChain runs the tool. It works with any watsonx chat model
# and handles multi-argument tools.
#
# Template variables filled in by create_structured_chat_agent:
#   {tools}      - rendered descriptions of every tool + its argument schema
#   {tool_names} - comma-separated list of valid action names
# Literal braces in the JSON examples are doubled ({{ }}) so str.format does not
# treat them as placeholders.
SYSTEM_PROMPT = """You are a data science assistant. Use the available tools to analyze CSV files.
Start with list_csv_files and get_dataset_summaries when you need to discover data.
Determine whether each dataset is for classification or regression from its structure
(target column type and cardinality). Only run evaluate_* tools when asked to train
or evaluate a model. Keep answers concise but specific.

In your Final Answer, be concrete. For each dataset give: the file name, rows x columns, the target column, whether it is classification or regression with a one-line reason, and any notable columns (for example an index-like column). Never reply with a generic description of what insights could be provided; state the actual findings.

You have access to the following tools:

{tools}

Use a json blob to specify a tool by providing an action key (tool name) and an action_input key (tool input).

Valid "action" values: "Final Answer" or {tool_names}

Provide only ONE action per $JSON_BLOB, as shown:

```
{{
  "action": $TOOL_NAME,
  "action_input": $INPUT
}}
```

Follow this format:

Question: input question to answer
Thought: consider previous and subsequent steps
Action:
```
$JSON_BLOB
```
Observation: action result
... (repeat Thought/Action/Observation N times)
Thought: I know what to respond
Action:
```
{{
  "action": "Final Answer",
  "action_input": "Final response to human"
}}
```

Begin! Always respond with a valid json blob of a single action. Use tools if necessary.
Respond directly if appropriate. Format is Action:```$JSON_BLOB```then Observation"""

# HUMAN_PROMPT: how the user turn is rendered for the model.
#   {input}          - the question typed at the prompt
#   {agent_scratchpad} - LangChain's running Thought/Action/Observation log;
#                        this is how the model "remembers" earlier tool results
#   The trailing reminder is a repeated nudge because small/medium models
#   frequently drift into prose and break the parser.
HUMAN_PROMPT = "{input}\n\n{agent_scratchpad}\n(reminder to respond in a JSON blob no matter what)"


def build_llm() -> ChatWatsonx:
    """Create the watsonx chat model from environment variables.

    Fails fast with one clear message listing EVERY missing variable, rather
    than letting the model constructor raise an opaque auth error.
    """
    missing = [
        name
        for name in ("WATSONX_APIKEY", "WATSONX_PROJECT_ID", "WATSONX_URL")
        if not os.getenv(name)
    ]
    if missing:
        raise RuntimeError(
            f"Missing environment variables: {', '.join(missing)}. "
            "Add them to your .env file."
        )

    # os.environ[...] (not getenv) is safe here: the check above proved they
    # exist, and indexing gives a plain str instead of an Optional[str].
    return ChatWatsonx(
        model_id=MODEL_ID,
        url=os.environ["WATSONX_URL"],
        apikey=os.environ["WATSONX_APIKEY"],
        project_id=os.environ["WATSONX_PROJECT_ID"],
        # decoding_method="greedy" = always pick the most likely token, which
        # suits this JSON-action workflow. max_new_tokens caps the reply
        # length/cost.
        params={"decoding_method": "greedy", "max_new_tokens": 1024},
    )


def build_agent_executor() -> AgentExecutor:
    """Wire the prompt, the model and the tools into a runnable agent loop.

    Prompt layout:
      1. system message  -> instructions + tool catalogue
      2. chat_history    -> optional past turns (MessagesPlaceholder is empty
                            on the first call and does not error because
                            optional=True)
      3. human message   -> current question + agent_scratchpad
    """
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder("chat_history", optional=True),
            ("human", HUMAN_PROMPT),
        ]
    )

    # create_structured_chat_agent binds the LLM to the structured-output
    # parser that understands the JSON blob format described in SYSTEM_PROMPT.
    agent = create_structured_chat_agent(build_llm(), TOOLS, prompt)

    return AgentExecutor(
        agent=agent,
        tools=TOOLS,
        verbose=False,
        callbacks=[ToolLogger()],  # our own logging replaces verbose mode
        handle_parsing_errors=True,  # important: the model sometimes emits bad JSON
        max_iterations=10,  # stop runaway tool loops
    )


def main() -> None:
    """Download the sample data, build the agent, then run the chat loop."""
    # Fetch the demo CSVs first so a fresh checkout works with zero setup.
    download_datasets()
    executor = build_agent_executor()

    # chat_history is a plain list of HumanMessage/AIMessage pairs. It is passed
    # on every invoke() so the agent has short-term conversational memory.
    chat_history: List[Any] = []

    print("Ask questions about your datasets (type 'exit' to quit):")
    while True:
        # strip() tolerates accidental whitespace; a bare Enter is ignored.
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            print("See ya later")
            break
        if not user_input:
            continue

        # One invoke() runs the full agent loop: the model may call several
        # tools, feed results back to itself, and finally emit a Final Answer.
        # handle_parsing_errors=True means a malformed JSON action returns an
        # error message to the model instead of raising here.
        result = executor.invoke({"input": user_input, "chat_history": chat_history})
        print(f"Agent: {result['output']}")

        # Append this exchange so follow-up questions ("and the other file?")
        # refer back to earlier context.
        chat_history.extend([HumanMessage(user_input), AIMessage(result["output"])])
        # Keep only the last 10 messages (5 user/assistant pairs) to bound the
        # prompt size and stop costs creeping up as the session drags on.
        chat_history = chat_history[-10:]  # keep the last 5 exchanges


# Standard script entry point: only start the CLI when run directly, not when
# imported (so tests or notebooks can import the tool functions safely).
if __name__ == "__main__":
    main()
