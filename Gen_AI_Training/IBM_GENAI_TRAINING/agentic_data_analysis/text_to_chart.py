"""
Pandas DataFrame agent on watsonx.ai (notebook-friendly: run cell by cell).

.env needs:
    WATSONX_APIKEY=...
    WATSONX_PROJECT_ID=your-project-id
    WATSONX_URL=https://us-south.ml.cloud.ibm.com   # use your region's URL
Optional:
    WATSONX_MODEL_ID=meta-llama/llama-4-maverick-17b-128e-instruct-fp8
    DATA_SOURCE=<URL or local CSV path>   # default: the student-mat.csv lab dataset

WARNING: create_pandas_dataframe_agent executes Python written by the model on
this machine (allow_dangerous_code=True). Run it locally or in a sandbox only.
"""

# %% Imports
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from langchain_core.agents import AgentAction
from langchain_core.runnables import RunnableLambda
from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain_ibm import WatsonxLLM  # replaces the deprecated ibm_watson_machine_learning import

try:
    import seaborn as sns
except ImportError:  # seaborn is optional
    sns = None

# %% Configuration (.env is loaded first so os.getenv sees it)
load_dotenv()

STUDENT_MAT_URL = (
    "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/"
    "ZNoKMJ9rssJn-QbJ49kOzA/student-mat.csv"
)
DATA_SOURCE = os.getenv("DATA_SOURCE", STUDENT_MAT_URL)
MODEL_ID = os.getenv(
    "WATSONX_MODEL_ID", "meta-llama/llama-4-maverick-17b-128e-instruct-fp8"
)

REQUIRED_VARS = ("WATSONX_APIKEY", "WATSONX_PROJECT_ID", "WATSONX_URL")
missing = [name for name in REQUIRED_VARS if not os.getenv(name)]
if missing:
    raise RuntimeError(
        f"Missing environment variables: {', '.join(missing)}. "
        "Add them to your .env file."
    )

# %% Load the dataframe (one source only; pd.read_csv accepts a URL or a path)
df = pd.read_csv(DATA_SOURCE)
df = df.loc[:, ~df.columns.str.startswith("Unnamed:")]  # drop saved index columns

print(df.head())
df.info()

# %% watsonx.ai model
llm = WatsonxLLM(
    model_id=MODEL_ID,
    url=os.environ["WATSONX_URL"],
    apikey=os.environ["WATSONX_APIKEY"],
    project_id=os.environ["WATSONX_PROJECT_ID"],
    params={
        "decoding_method": "greedy",  # deterministic, so temperature is not needed
        "max_new_tokens": 1024,
    },
)

# %% Agent
# A custom prefix replaces the default one, so it must still tell the model
# what `df` is and which tool runs code (python_repl_ast).
PREFIX = (
    "You are working with a pandas dataframe in Python. The name of the "
    "dataframe is `df`. Use the python_repl_ast tool to inspect the data "
    "(columns, dtypes, value counts, ...) before answering. Always respond "
    "using the Action/Action Input/Final Answer format and never output raw "
    "data directly; summarise it instead.\n"
    "Action Input must be plain Python: no backticks, no markdown fences, and "
    "never write the word Observation yourself.\n"
    "PLOTTING: when asked for a chart, first check the columns you need with "
    "the tool. Then give a Final Answer containing (1) one or two sentences "
    "saying what the chart shows and (2) exactly ONE ```python code block that "
    "draws the chart from `df`. `plt` (matplotlib.pyplot), `sns` (seaborn), "
    "`pd` and `np` are already imported. The code must be self-contained, use "
    "only columns that exist, set titles and axis labels, use subplots for "
    "several charts, and must NOT call plt.show(). The application runs your "
    "code and displays the figure."
)

agent = create_pandas_dataframe_agent(
    llm,
    df,
    prefix=PREFIX,
    verbose=False,
    return_intermediate_steps=True,  # lets you read the code the model ran
    agent_executor_kwargs={"handle_parsing_errors": True},
    allow_dangerous_code=True,  # required by langchain-experimental >= 0.0.5x
)


# %% Plot helpers: take the plotting code from the agent, run it here, show it
CODE_BLOCK = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
PLOT_HINTS = ("plt.", ".plot(", "sns.")


def strip_wrappers(code: str) -> str:
    """Remove a stray trailing 'Observation', backticks and a 'python' prefix."""
    code = re.sub(r"\s*Observation\s*$", "", code.strip())
    code = code.strip().strip("`").strip()
    code = re.sub(r"^python\s*\n", "", code, flags=re.IGNORECASE)
    return code.strip().strip("`").strip()


def clean_code(code: str) -> str:
    """strip_wrappers() plus removal of plt.show() (we call show() once)."""
    code = strip_wrappers(code)
    code = re.sub(r"(;\s*)?plt\.show\(\)\s*;?", "", code)
    return code.strip().strip("`").strip()


def find_plot_code(result: dict):
    """Return plotting code from the final answer, else from the tool calls."""
    for block in CODE_BLOCK.findall(result["output"]):
        code = clean_code(block)
        if any(hint in code for hint in PLOT_HINTS):
            return code
    for action, _ in reversed(result["intermediate_steps"]):
        code = clean_code(str(action.tool_input))
        if any(hint in code for hint in PLOT_HINTS):
            return code
    return None


def run_plot_code(code: str) -> bool:
    """Execute plotting code on a copy of df and display the figure."""
    plt.close("all")
    namespace = {"df": df.copy(), "pd": pd, "np": np, "plt": plt, "sns": sns}
    try:
        exec(code, namespace)  # same trust level as allow_dangerous_code=True
    except Exception as e:
        print(f"Plot code failed: {type(e).__name__}: {e}")
        return False
    plt.show()
    return True


# %% Clean the model's Action Input before the tool runs
# watsonx can return the stop string ("Observation") at the end of its reply. The
# ReAct parser then treats it as part of the code and python_repl_ast raises a
# SyntaxError. This step strips it (and backticks) from every tool call.
def _fix_action(output):
    if isinstance(output, AgentAction) and isinstance(output.tool_input, str):
        return AgentAction(
            tool=output.tool,
            tool_input=strip_wrappers(output.tool_input),
            log=output.log,
        )
    return output


agent.agent.runnable = agent.agent.runnable | RunnableLambda(_fix_action)


# %% Helper: ask a question; plots are drawn here, once
def ask(question: str, show_code: bool = True) -> dict:
    # Silence plt.show() while the agent runs so nothing is drawn twice;
    # the figure is displayed by run_plot_code() below.
    real_show = plt.show
    plt.show = lambda *args, **kwargs: None
    try:
        result = agent.invoke({"input": question})
    finally:
        plt.show = real_show

    answer = CODE_BLOCK.sub("", result["output"]).strip()
    print(f"Agent: {answer}")

    code = find_plot_code(result)
    if code:
        if show_code:
            print("--- plotting code ---")
            print(code)
        run_plot_code(code)
    return result


# %% Example questions (run one at a time)
# ask("How many rows and columns does the dataframe have?")
# ask("Show the distribution of final grade G3 as a histogram.")
# ask("Create a bar chart of average G3 by sex and a boxplot of G3 by studytime.")

# %% Interactive loop (runs when executed as a script)
if __name__ == "__main__":
    print(f"Loaded data: {df.shape[0]:,} rows x {df.shape[1]} columns")
    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if question:
            ask(question)