"""KnowledgeVault web app. Run with: streamlit run app.py"""

import html
import itertools
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import date
from urllib.parse import urlsplit

import streamlit as st

from knowledge_vault import hardware, rag, web
from knowledge_vault.config import api_key_from_env
from knowledge_vault.llm import LLM, PROVIDERS, ModelConfig, Status
from knowledge_vault.loaders import SUPPORTED_EXTENSIONS
from knowledge_vault.store import SetupError
from knowledge_vault.vault import SAMPLE_PROJECTS, Project, Vault

st.set_page_config(page_title="KnowledgeVault", page_icon=":material/menu_book:", layout="centered")

EXAMPLES = {
    "Home (sample)": [
        "When does my car insurance renew?",
        "How much is the late fee if I pay rent 10 days late?",
        "What do I pay if I cancel my phone contract in month 20?",
        "When is my tax payment due, and how much is it?",
    ],
    "Lumen Desk (sample)": [
        "Who can approve a 25% discount?",
        "What service credit applies if uptime drops to 98%?",
        "Where is EU customer data stored?",
        "What was net revenue retention in Q3?",
    ],
}
FORMATS = "PDF, Word, PowerPoint, HTML, Markdown, CSV and text files"
AVATARS = {"user": ":material/person:", "assistant": ":material/menu_book:"}
FILE_ICONS = {
    "pdf": ":material/picture_as_pdf:", "docx": ":material/description:", "pptx": ":material/slideshow:",
    "csv": ":material/table_chart:", "html": ":material/code:", "htm": ":material/code:",
    "md": ":material/article:", "markdown": ":material/article:", "txt": ":material/notes:",
}
VIEWS = {"Ask": ":material/forum:", "Documents": ":material/folder_open:", "Dates": ":material/event:",
         "Settings": ":material/tune:"}


# --- shared resources -----------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading the embedding model (the first run downloads about 80 MB)...")
def get_vault() -> Vault:
    vault = Vault()
    if vault.settings.demo_mode and not vault.projects():
        vault.add_sample_projects()
    return vault


@dataclass
class Job:
    """Indexing that runs in the background, so the app stays usable while a big folder is read."""
    done: int = 0
    total: int = 0
    current: str = ""
    finished: bool = False
    summary: str = ""
    changed: bool = False   # anything added, updated, removed or unreadable (otherwise stay quiet)
    errors: list = field(default_factory=list)
    started: float = field(default_factory=time.time)


@st.cache_resource
def jobs() -> dict[str, Job]:
    return {}


def start_sync(project: Project) -> None:
    running = jobs().get(project.id)
    if running and not running.finished:
        return
    job = jobs()[project.id] = Job()

    def progress(done, total, name):
        job.done, job.total, job.current = done, total, name

    def run():
        try:
            report = project.sync(progress)
            job.summary, job.errors = report.summary(), report.errors
            job.changed = bool(report.added or report.updated or report.removed or report.errors)
        except Exception as error:
            job.summary, job.changed = f"Indexing stopped: {error}", True
        job.finished = True

    threading.Thread(target=run, daemon=True).start()


@dataclass
class PaperJob:
    """Working through a test's questions one by one takes minutes on a laptop, so it runs in the background:
    clicking around the app doesn't stop it, and the answers are saved to the chat when it ends."""
    filename: str
    total: int
    results: list = field(default_factory=list)
    current: int = 0        # the question being worked on
    working: str = ""       # its working so far
    stopped: bool = False
    finished: bool = False


@st.cache_resource
def paper_jobs() -> dict[tuple, PaperJob]:
    return {}


def start_paper(project: Project, paper, llm: LLM, key: tuple, save) -> None:
    job = paper_jobs()[key] = PaperJob(paper.document.filename, len(paper.questions))

    def run():
        error = ""
        for item in paper.questions:
            where = paper.places.get(item.number, "")
            if item.is_picture:
                job.results.append({"number": item.number, "picture": True, "where": where})
                continue
            job.current, job.working = item.number, ""
            try:
                for token in project.solve_stream(item, llm):
                    job.working += token
                    if job.stopped:
                        break
            except Exception as problem:  # the model went away, a bad key...
                error = str(problem).splitlines()[0][:200] if str(problem) else type(problem).__name__
                break
            if job.stopped:
                break  # a half-written answer isn't an answer
            choice = rag.read_choice(job.working, item)
            job.results.append({"number": item.number, "choice": choice, "where": where,
                                "option": item.options.get(choice, "") if item.options else "",
                                "lettered": bool(item.options), "working": job.working.strip()})
        try:
            save(paper_message(job, paper, llm.label, error))
        finally:
            job.finished = True

    threading.Thread(target=run, daemon=True).start()


def paper_line(result: dict) -> str:
    if result.get("picture"):
        return f"{result['number']}. not answered (a picture)"
    if not result.get("choice"):
        return f"{result['number']}. not sure"
    if result.get("lettered"):
        return f"{result['number']}. ({result['choice']}) {result['option']}".rstrip()
    return f"{result['number']}. {result['choice']}"


def paper_message(job: PaperJob, paper, model: str, error: str) -> dict:
    return {"content": "\n".join(paper_line(r) for r in job.results) or "No questions were answered.",
            "paper": {"filename": job.filename, "total": job.total, "results": job.results, "missing": paper.missing,
                      "others": paper.others, "stopped": job.stopped, "error": error},
            "model": model}


@st.cache_resource
def warmed_up() -> set:
    return set()


def warm_up(config: ModelConfig) -> None:
    """Load a local model in the background as soon as it's chosen, so the first answer doesn't wait for it."""
    key = (config.url, config.model)
    if config.provider != "ollama" or key in warmed_up():
        return
    warmed_up().add(key)
    threading.Thread(target=lambda: _quietly(hardware.warm_up, config.url, config.model), daemon=True).start()


def _quietly(function, *args):
    try:
        function(*args)
    except Exception:
        pass


@st.cache_data(ttl=60, show_spinner=False)
def fetch_models(provider: str, base_url: str, api_key: str) -> tuple[list[str], str]:
    try:
        return LLM(ModelConfig(provider, "", base_url, api_key)).list_models(), ""
    except Exception as error:
        return [], str(error).splitlines()[0][:200]


@st.cache_data(ttl=15, show_spinner=False)
def check_model(config: ModelConfig) -> Status:
    return LLM(config).status()


try:
    vault = get_vault()
except SetupError as error:
    st.error(str(error), icon=":material/build:")
    st.stop()
demo = vault.settings.demo_mode

st.session_state.setdefault("project_id", None)
st.session_state.setdefault("chat_id", None)
st.session_state.setdefault("demo_messages", {})   # the online demo keeps chats in the browser session only
st.session_state.setdefault("processed_uploads", set())
st.session_state.setdefault("api_keys", {})        # typed API keys: this browser session only, never saved
st.session_state.setdefault("demo_models", {})     # the online demo: each visitor's model choice, not shared


def model_config(project: Project) -> ModelConfig:
    """The project's model, with any API key typed in this browser session."""
    chosen = st.session_state.demo_models.get(project.id) if demo else None
    config = project.model_config() if chosen is None else ModelConfig(
        chosen["provider"], chosen["model"], chosen["base_url"], api_key_from_env(chosen["provider"]))
    typed = st.session_state.api_keys.get(config.provider)
    return replace(config, api_key=typed) if typed else config


def save_model(project: Project, chosen: dict) -> None:
    if demo:
        st.session_state.demo_models[project.id] = chosen
    else:
        project.update_settings(model=chosen)


# --- small helpers --------------------------------------------------------------------------------

def md_escape(text: str) -> str:
    """Show file names literally, even if they contain Markdown characters."""
    return re.sub(r"([\\`*_\[\]<>#|~$])", r"\\\1", text)


def no_images(text: str) -> str:
    """Markdown from documents, models or people, with images left as text: showing one would contact its server."""
    return text.replace("![", "!\\[")


def plain_text(text: str, style: str) -> None:
    """Text shown exactly as written. st.html reads no Markdown, so nothing in it can load from elsewhere."""
    st.html(f"<div style='white-space:pre-wrap;{style}'>{html.escape(text)}</div>")


def stream_answer(tokens) -> str:
    """Like st.write_stream, but never draws an image. Returns the text as the model wrote it."""
    box, text = st.empty(), ""
    for token in tokens:
        text += token
        box.markdown(no_images(text))
    return text


def highlight_citations(text: str, passages: list[rag.Passage]) -> str:
    """[1] becomes a blue badge for a document and a violet one for a web page."""
    web_numbers = {p.number for p in passages if p.origin == "web"}

    def badge(match):
        numbers = [int(n) for n in re.findall(r"\d+", match.group(1))]
        color = "violet" if numbers and all(n in web_numbers for n in numbers) else "blue"
        return f" :{color}-badge[{match.group(1)}]"
    return re.sub(r"\[(\d+(?:\s*,\s*\d+)*)\]", badge, text)


def match_strength(score: float) -> str:
    return "strong match" if score >= 0.55 else "good match" if score >= 0.40 else "weak match"


def passages_from(items) -> list[rag.Passage]:
    return [p if isinstance(p, rag.Passage) else rag.Passage(**p) for p in items or []]


def current_project() -> Project | None:
    projects = vault.projects()
    if not projects:
        return None
    ids = [p.id for p in projects]
    if st.session_state.project_id not in ids:
        st.session_state.project_id = ids[0]
        st.session_state.chat_id = None
    return projects[ids.index(st.session_state.project_id)]


def open_project(project_id: str) -> None:
    st.session_state.project_id = project_id
    st.session_state.chat_id = None
    st.session_state.pop("web_offer", None)
    st.session_state.pop("view", None)  # an empty project opens on Documents, a full one on Ask


def browse_for_folder() -> str:
    """Open the system folder picker. Runs in its own process, so it works from Streamlit's worker thread."""
    code = ("import tkinter as t, tkinter.filedialog as f; r = t.Tk(); r.withdraw(); "
            "r.attributes('-topmost', True); print(f.askdirectory(title='Choose a folder for KnowledgeVault'))")
    try:
        result = subprocess.run([sys.executable, "-X", "utf8", "-c", code], capture_output=True, encoding="utf-8",
                                timeout=600)  # utf8: folder names in any script
        return result.stdout.strip()
    except Exception:
        return ""


# --- chats (saved in the vault, or in the browser session for the online demo) -----------------------

def chat_history(messages: list[dict]) -> list[tuple[str, str]]:
    """The chat's (question, answer) pairs, so a follow-up question can be understood."""
    return [(q["content"], a.get("content", "")) for q, a in zip(messages, messages[1:])
            if q["role"] == "user" and a["role"] == "assistant"]


def chat_messages(project: Project) -> list[dict]:
    chat_id = st.session_state.chat_id
    if chat_id is None:
        return []
    if demo:
        return st.session_state.demo_messages.get((project.id, chat_id), [])
    try:
        return project.messages(chat_id)
    except KeyError:
        st.session_state.chat_id = None
        return []


def save_message(project: Project, role: str, payload: dict, question: str = "") -> None:
    if st.session_state.chat_id is None:
        st.session_state.chat_id = (len(st.session_state.demo_messages) + 1) if demo else project.new_chat(question)
    if demo:
        st.session_state.demo_messages.setdefault((project.id, st.session_state.chat_id), []).append(
            {"role": role, **payload})
    else:
        project.add_message(st.session_state.chat_id, role, payload)


def chat_button(project: Project, chat) -> None:
    """A chat in the sidebar. The open one also has a button to delete it."""
    active = chat.id == st.session_state.chat_id
    left, right = st.columns([5, 1], vertical_alignment="center") if active else (st, None)
    if left.button(md_escape(chat.title), key=f"chat-{chat.id}", type="secondary" if active else "tertiary",
                   icon=":material/chat_bubble:" if active else None, width="stretch"):
        st.session_state.chat_id = chat.id
        st.session_state.view = "Ask"
        st.session_state.pop("web_offer", None)
        st.rerun()
    if active and right.button("", icon=":material/delete:", type="tertiary", key=f"del-chat-{chat.id}",
                               help="Delete this chat", disabled=(project.id, chat.id) in paper_jobs()):
        project.delete_chat(chat.id)
        st.session_state.chat_id = None
        st.session_state.pop("web_offer", None)
        st.rerun()


# --- model settings -------------------------------------------------------------------------------

def choose_model(project: Project) -> None:
    """Any provider and model, saved per project. API keys typed here stay in this browser session."""
    current = model_config(project)
    saved = {"provider": current.provider, "model": current.model, "base_url": current.base_url}
    # Save only what is changed here. If another window saved something else since this one last drew, the controls
    # get new keys so they start again from what is saved, and nothing old is written back.
    flag = f"model-changed-{project.id}"  # cleared only once acted on: a click elsewhere can restart this run
    changed = st.session_state.get(flag, False)
    seen = st.session_state.get(f"model-seen-{project.id}", saved)
    version = st.session_state.get(f"model-version-{project.id}", 0)
    if seen != saved:
        changed, version = False, version + 1
        st.session_state.pop(flag, None)
        st.session_state[f"model-version-{project.id}"] = version
    st.session_state[f"model-seen-{project.id}"] = saved
    suffix = f"-{version}" if version else ""

    def touched():
        st.session_state[flag] = True

    options = [p for p in PROVIDERS if not demo or (not PROVIDERS[p].local and p != "custom")]
    if current.provider not in options:
        options.insert(0, current.provider)

    provider = st.selectbox("Provider", options, index=options.index(current.provider),
                            format_func=lambda p: PROVIDERS[p].label if p in PROVIDERS else p,
                            key=f"provider-{project.id}{suffix}", on_change=touched)
    spec = PROVIDERS.get(provider, PROVIDERS["custom"])
    same = provider == current.provider

    api_key = current.api_key if same else api_key_from_env(provider)
    if spec.needs_key or provider == "custom":
        typed = st.text_input(
            "API key", type="password", key=f"key-{provider}", on_change=touched,
            value=st.session_state.api_keys.get(provider, ""),
            placeholder="Using the key from your environment" if api_key else "Paste your API key",
            help="Kept for this browser session only. Never written to disk."
                 + (f" Get one at {spec.key_url}" if spec.key_url else ""),
        ).strip()
        if typed:
            st.session_state.api_keys[provider] = typed
        api_key = typed or api_key

    base_url = current.base_url if same else ""
    # The online demo never takes an address from visitors: it would let them make the server call any URL.
    if not demo and (provider == "custom" or spec.local and st.toggle(
            "Use a different server address", key=f"custom-url-{project.id}-{provider}{suffix}", on_change=touched,
            value=bool(base_url and base_url != spec.base_url))):
        base_url = st.text_input("Server address", value=base_url or spec.base_url,
                                 key=f"url-{project.id}-{provider}{suffix}", on_change=touched,
                                 placeholder="https://your-endpoint/v1",
                                 help="Any server that speaks the OpenAI chat completions API").strip()

    models, error = ([], "")
    if (base_url or spec.base_url) and (api_key or not spec.needs_key):
        models, error = fetch_models(provider, base_url, api_key)

    preferred = current.model if same else spec.default_model
    if f"{preferred}:latest" in models:
        preferred = f"{preferred}:latest"
    elif models and preferred not in models and not spec.local and not (same and current.model):
        preferred = ""  # a hosted provider's live list wins over our built-in suggestion
    choices = list(dict.fromkeys(([preferred] if preferred else []) + models))
    model = st.selectbox("Model", choices, index=0 if choices else None,
                         key=f"model-{project.id}-{provider}{suffix}", on_change=touched,
                         accept_new_options=True, placeholder="Type a model name",
                         help="Pick from the list, or type any model name the provider offers") or ""

    chosen = {"provider": provider, "model": model, "base_url": base_url}
    fills_a_blank = same and model and not current.model
    if chosen != saved and (changed or fills_a_blank):
        save_model(project, chosen)
        st.session_state[f"model-seen-{project.id}"] = chosen
    st.session_state.pop(flag, None)

    status = check_model(model_config(project))
    if status.ready:
        st.success(status.message, icon=":material/check_circle:")
        if error:
            st.caption(f":material/error: Couldn't load the model list: {error}")
    else:
        st.warning(status.message, icon=":material/warning:")

    if provider == "ollama" and not demo:
        recommendation = hardware.recommend()
        memory = hardware.total_memory_gb()
        installed = recommendation.model in models or f"{recommendation.model}:latest" in models
        st.caption(f":material/memory: This computer has {memory:.0f} GB of memory. Recommended: "
                   f"**{recommendation.model}** ({recommendation.size_gb:.1f} GB download), {recommendation.reason}.")
        if not installed and models is not None and not error and st.button(
                f"Download {recommendation.model}", icon=":material/download:", key=f"pull-{project.id}"):
            bar = st.progress(0.0, text="Starting the download...")
            try:
                for text, fraction in hardware.pull(recommendation.model, base_url or spec.base_url):
                    bar.progress(min(fraction, 1.0), text=text.capitalize())
                save_model(project, {"provider": "ollama", "model": recommendation.model, "base_url": base_url})
                fetch_models.clear()
                check_model.clear()
                st.rerun()
            except Exception as error:
                st.error(f"Download failed: {error}", icon=":material/error:")


# --- answers --------------------------------------------------------------------------------------

def render_passages(passages: list[rag.Passage], project: Project | None = None, key: str = "",
                    open_first: bool = False) -> None:
    for i, p in enumerate(passages):
        if p.origin == "web":
            label = f":violet-badge[{p.number}] :material/public: {md_escape(p.where or p.source)} :gray[· {p.source}]"
        else:
            label = f"**[{p.number}]** {md_escape(p.label)} :gray[· {match_strength(p.score)}]"
        with st.expander(label, expanded=open_first and i == 0):
            plain_text(p.text, "font-size:0.9rem")
            if p.origin == "web":
                st.caption(f"[Open the page]({p.url})")
                if project and not demo and st.button("Save this page to the project", icon=":material/bookmark_add:",
                                                      key=f"save-{key}-{p.number}", type="tertiary"):
                    with st.spinner("Saving..."):
                        result = project.save_web_page(p)
                    st.toast(f"{result.filename}: {result.message}",
                             icon=":material/check_circle:" if result.status != "error" else ":material/error:")


def render_quotes(quotes: list[dict]) -> None:
    for quote in quotes:
        st.markdown(f"> {md_escape(quote['line'])}  \n> :gray[— {md_escape(quote['label'])}]")


def render_paper(message: dict) -> None:
    paper = message["paper"]
    results = paper["results"]
    answered = sum(1 for r in results if r.get("choice"))
    st.caption(f":material/quiz: **{md_escape(paper['filename'])}**: {answered} of {paper['total']} questions answered, "
               "each one on its own. Open an answer to check the model's working: language models make mistakes, "
               "most of all small local ones with arithmetic and logic puzzles.")
    pictures = [r["number"] for r in results if r.get("picture")]
    for r in results:
        if r.get("picture"):
            continue
        label = (f"**{md_escape(paper_line(r))}**" if r.get("choice") else
                 f"**{r['number']}.** :orange[not sure: no single answer was given]")
        with st.expander(label):
            st.markdown(no_images(r["working"]).replace("$", "\\$"))
            if r.get("where"):
                st.caption(f"Question {r['number']}, {md_escape(paper['filename'])}, {r['where']}")
    if pictures:
        numbers = (f"{pictures[0]} to {pictures[-1]}" if len(pictures) > 2
                   and pictures == list(range(pictures[0], pictures[-1] + 1)) else ", ".join(map(str, pictures)))
        which = "This question is a picture" if len(pictures) == 1 else "These questions are pictures"
        st.caption(f":material/image: Not answered: {numbers}. {which}, and only a document's text can be read.")
    if paper["missing"]:
        st.caption(f"Not in the paper: question {', '.join(map(str, paper['missing']))}.")
    if paper["stopped"]:
        st.caption(":material/stop_circle: Stopped before the end.")
    if paper["error"]:
        st.error(no_images(f"The language model returned an error: {paper['error']}"), icon=":material/error:")
    if paper["others"]:
        st.caption(f"Other documents with questions: {md_escape(', '.join(paper['others']))}. Name one in your "
                   "question to use it instead.")
    if message.get("model"):
        st.caption(f":material/neurology: Answered by {message['model']}")


def render_answer(message: dict, project: Project, key: str) -> None:
    if message.get("paper"):
        render_paper(message)
        return
    passages = passages_from(message.get("retrieved"))
    if message.get("search_only"):
        st.markdown("**Best-matching passages**")
        st.caption("No language model is connected, so here are the passages that match best. "
                   "Choose a model under **Settings** to get written answers.")
        render_passages(passages, project, key, open_first=True)
        return
    if message.get("error"):
        st.error(no_images(message["content"]), icon=":material/error:")
        render_passages(passages, project, key)
        return
    if message.get("web_query"):
        st.caption(f':material/public: Searched {web.default_provider().name} for "{md_escape(message["web_query"])}"')
    if message.get("quotes"):
        st.caption(":material/format_quote: From your documents")
        render_quotes(message["quotes"])
    st.markdown(no_images(highlight_citations(message["content"], passages)))
    if message.get("flagged"):
        st.warning(f"Check this answer: {', '.join(message['flagged'])} doesn't appear in the sources it was given.",
                   icon=":material/fact_check:")
    cited = passages_from(message.get("cited"))
    if cited:
        st.caption("Sources")
        render_passages(cited, project, key)
    elif passages and not rag.is_refusal(message["content"]):
        st.caption("The model didn't cite a specific passage. It was given these:")
        render_passages(passages, project, key)
    if message.get("model"):
        where = " and the web" if any(p.origin == "web" for p in passages) else ""
        st.caption(f":material/neurology: Answered by {message['model']} from your documents{where}")


def answer(project: Project, question: str, llm: LLM, status: Status, web_passages=None, history=None) -> dict:
    """Answer in the open chat bubble and return the message to save."""
    if not status.ready:
        passages = project.retrieve(question)
        message = ({"content": "", "retrieved": [p.to_dict() for p in passages], "search_only": True}
                   if passages else {"content": rag.NOT_FOUND, "not_found": True})
        render_answer(message, project, "live")
        return message

    passages, tokens = project.ask_stream(question, llm=llm, extra=web_passages, history=history)
    if tokens is None:
        message = {"content": rag.NOT_FOUND, "not_found": True}
        render_answer(message, project, "live")
        return message

    summary = not web_passages and project.summary_document(question) is not None  # no single line sums it up
    quotes = [{"line": line, "label": p.label, "number": p.number} for line, p in rag.best_lines(question, passages, 1)
              if p.origin == "document" and p.score >= rag.QUOTE_MIN_SCORE] if not web_passages and not summary else []
    if quotes:
        st.caption(":material/format_quote: From your documents")
        render_quotes(quotes)
    try:
        # On a laptop CPU the model reads for several seconds before its first word: say so meanwhile.
        noun = "passage" if len(passages) == 1 else "passages"
        with st.spinner(f"Reading {len(passages)} {noun}..."):
            tokens = iter(tokens)
            first = next(tokens, "")
        text = stream_answer(itertools.chain([first], tokens))
    except Exception as error:  # model went away, rate limit, bad key...
        message = {"content": f"The language model returned an error: {error}", "error": True,
                   "retrieved": [p.to_dict() for p in passages]}
        render_answer(message, project, "live")
        return message

    text = rag.finish(text, question, passages)
    cited = rag.cited(text, passages)
    # Shown at once while the model read; kept only if the answer rests on the passage it came from.
    quotes = [q for q in quotes if not rag.is_refusal(text) and (not cited or q["number"] in {p.number for p in cited})]
    message = {"content": text, "quotes": quotes, "cited": [p.to_dict() for p in cited],
               "retrieved": [] if rag.is_refusal(text) else [p.to_dict() for p in passages],
               "flagged": rag.unsupported_figures(text, question, passages), "model": llm.label,
               "not_found": rag.is_refusal(text)}
    return message  # shown in full (badges, sources, checks) after the rerun, from the saved chat


def web_offer(project: Project, question: str, key: str) -> None:
    """After an answer: offer to look on the web, showing exactly what would be sent."""
    if demo:
        return
    if not project.allow_web:
        st.caption(":material/public_off: Web lookup is off for this project; turn it on in **Settings**.")
        return
    offer = st.session_state.get("web_offer")
    if offer and offer["key"] == key:
        with st.container(border=True):
            st.markdown(":material/public: **Search the web**")
            query = st.text_input("This is the only thing that will leave your computer. Edit it if you like:",
                                  value=offer["query"], key=f"web-query-{key}")
            left, right = st.columns(2)
            if left.button("Send this search", type="primary", icon=":material/send:", key=f"web-send-{key}",
                           disabled=not query.strip()):
                st.session_state.web_offer = {**offer, "query": query, "go": True}
                st.rerun()
            if right.button("Cancel", key=f"web-cancel-{key}", type="tertiary"):
                st.session_state.pop("web_offer")
                st.rerun()
    elif st.button("Search the web too", icon=":material/travel_explore:", type="tertiary", key=f"web-{key}"):
        st.session_state.web_offer = {"key": key, "question": question, "query": web.suggest_query(question)}
        st.rerun()


# --- sidebar: projects and chats ------------------------------------------------------------------

project = current_project()

with st.sidebar:
    st.markdown("### :material/menu_book: KnowledgeVault")
    st.caption("A private AI for your documents. It runs on this computer.")

    if project:
        projects = vault.projects()
        names = {p.id: p.name for p in projects}
        choice = st.selectbox("Project", list(names), index=list(names).index(project.id),
                              format_func=names.get)  # no key: a new or deleted project resets it to the current one
        if choice != project.id:
            open_project(choice)
            st.rerun()
        if not demo:
            with st.popover("New project", icon=":material/add:", width="stretch"):
                new_name = st.text_input("Name", placeholder="e.g. Thesis, Client A, Home", key="new-project-name")
                if st.button("Create", type="primary", disabled=not new_name.strip(), key="create-project"):
                    try:
                        created = vault.create_project(new_name)
                        open_project(created.id)
                        st.session_state.view = "Documents"
                        st.rerun()
                    except ValueError as error:
                        st.error(str(error))

        st.space("small")
        st.caption("**CHATS**")
        if st.button("New chat", icon=":material/add_comment:", type="tertiary", key="new-chat"):
            st.session_state.chat_id = None
            st.session_state.view = "Ask"
            st.session_state.pop("web_offer", None)
            st.rerun()
        chats = [] if demo else project.chats()
        for chat in chats[:30]:
            chat_button(project, chat)
        if chats[30:]:
            with st.expander("Older chats", expanded=st.session_state.chat_id in {c.id for c in chats[30:]}):
                for chat in chats[30:]:
                    chat_button(project, chat)
        if demo:
            st.caption("Chats in the online demo are not saved.")

    st.space("medium")
    st.caption("[Source code on GitHub](https://github.com/rahibchy/knowledge-vault)")


# --- first run: no projects -----------------------------------------------------------------------

if project is None:
    st.title("Your private knowledge vault")
    st.markdown("Ask questions about your own files and get answers with the exact source. Everything runs on this "
                "computer: your documents are never uploaded.")
    with st.container(border=True):
        st.markdown("#### :material/create_new_folder: Create a project")
        st.caption("A project is a set of folders, kept separate from your other projects. "
                   "For example one for home paperwork, one for a client, one for your studies.")
        name = st.text_input("Project name", placeholder="e.g. Home paperwork")
        if st.button("Create project", type="primary", disabled=not name.strip()):
            open_project(vault.create_project(name).id)
            st.session_state.view = "Documents"
            st.rerun()
    with st.container(border=True):
        st.markdown("#### :material/science: Or explore the samples")
        st.caption("Two sample projects: a fictional person's home paperwork, and a fictional software company.")
        if st.button("Add the sample projects", icon=":material/library_add:"):
            with st.spinner("Indexing the sample documents..."):
                made = vault.add_sample_projects()
            if made:
                open_project(made[0].id)
            st.rerun()
    st.stop()


# --- project header -------------------------------------------------------------------------------

documents = project.documents()
config = model_config(project)
llm = LLM(config)
status = check_model(config)
if status.ready:
    warm_up(config)

st.title(project.name)
hosted = status.ready and urlsplit(config.url).hostname not in {"localhost", "127.0.0.1", "::1"}
mode = (":material/public: web lookup allowed" if project.allow_web
        else ":material/cloud: hosted model" if hosted else ":material/wifi_off: offline")
answered_by = f"answers by **{md_escape(config.model)}**" if status.ready else "search only (no model connected)"
st.caption(f"{len(documents)} document{'s' * (len(documents) != 1)} · {answered_by} · {mode}")

if not demo and not st.session_state.get(f"synced-{project.id}") and project.folders():
    st.session_state[f"synced-{project.id}"] = True
    start_sync(project)  # pick up files added or changed since last time, in the background
job = jobs().get(project.id)
default_view = "Ask" if documents or (job and not job.finished) else "Documents"
st.session_state.setdefault("view", default_view)
view = st.segmented_control("View", list(VIEWS),
                            format_func=lambda v: f"{VIEWS[v]} {v}", key="view", label_visibility="collapsed") or "Ask"


@st.fragment(run_every=1.0)
def indexing_status(project_id: str) -> None:
    job = jobs().get(project_id)
    if not job:
        return
    if not job.finished:
        fraction = job.done / job.total if job.total else 0.0
        st.progress(fraction, text=f"Indexing {job.done + (1 if job.current else 0)} of {job.total}: {job.current}"
                    if job.total else "Looking for changes...")
    elif not st.session_state.get(f"seen-{project_id}-{job.started}"):
        st.session_state[f"seen-{project_id}-{job.started}"] = True
        if job.changed:
            st.session_state.sync_note = (job.summary, job.errors)
            st.rerun()  # the whole page, so document counts update


if job and not st.session_state.get(f"seen-{project.id}-{job.started}"):
    indexing_status(project.id)
note = st.session_state.pop("sync_note", None)
if note:
    st.success(f"Indexing finished: {note[0]}", icon=":material/check_circle:")
    for name, problem in note[1][:5]:
        st.caption(f":material/error: {md_escape(name)}: {problem}")


# --- view: ask ------------------------------------------------------------------------------------

def recent_lines(text: str, size: int = 500) -> str:
    """The end of the working so far, from the start of a line."""
    if len(text) <= size:
        return text
    tail = text[-size:]
    return tail[tail.find("\n") + 1:] if "\n" in tail else tail


@st.fragment(run_every=1.0)
def paper_progress(key: tuple) -> None:
    job = paper_jobs().get(key)
    if not job:
        return
    if job.finished:
        paper_jobs().pop(key, None)
        st.rerun()  # the whole page: the saved answers replace this
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        done = len(job.results)
        st.progress(done / max(job.total, 1),
                    text=f"Answering the questions in {job.filename} one at a time: {done} of {job.total} done")
        if job.results:
            st.markdown("  \n".join(md_escape(paper_line(r)) for r in job.results))
        if not job.stopped and job.current:
            st.caption(f"Working on question {job.current}...")
            plain_text(recent_lines(job.working), "font-size:0.8rem;opacity:0.6")
        if job.stopped:
            st.caption("Stopping...")
        elif st.button("Stop", icon=":material/stop_circle:", key=f"stop-paper-{key}"):
            job.stopped = True


def view_ask() -> None:
    messages = chat_messages(project)
    if not documents:
        st.info("This project has no documents yet. Add a folder under **Documents**.", icon=":material/folder_open:")

    for i, message in enumerate(messages):
        with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
            if message["role"] == "user":
                st.markdown(no_images(message["content"]))
            else:
                render_answer(message, project, f"m{i}")
                if i == len(messages) - 1 and status.ready and not message.get("web_query") and not message.get("paper"):
                    question = messages[i - 1]["content"] if i else ""
                    earlier = rag.follow_up_context(question, chat_history(messages[:i - 1])) if i else ""
                    web_offer(project, f"{earlier} {question}".strip(), f"m{i}")  # "what about X?" alone means little

    offer = st.session_state.get("web_offer")
    if offer and offer.get("go"):
        st.session_state.pop("web_offer")
        with st.chat_message("assistant", avatar=AVATARS["assistant"]):
            with st.spinner(f"Searching the web for: {offer['query']}"):
                try:
                    found = project.web_passages(offer["query"], offer["question"])
                except Exception as error:
                    found, problem = [], str(error)
                else:
                    problem = "" if found else "No usable pages were found."
            if not found:
                st.warning(f"Web search didn't help: {problem}", icon=":material/public_off:")
                return
            message = answer(project, offer["question"], llm, status, web_passages=found)
            message["web_query"] = offer["query"]
        save_message(project, "assistant", message)
        st.rerun()

    clicked = None
    if documents and not messages and project.name in EXAMPLES:
        # A fresh key per question asked, so a pick from an earlier chat isn't sent again.
        clicked = st.pills("Try asking", EXAMPLES[project.name],
                           key=f"example-{project.id}-{st.session_state.get('asked', 0)}")
    paper_key = (project.id, st.session_state.chat_id)
    busy = paper_key in paper_jobs()
    if busy:
        paper_progress(paper_key)
    question = st.chat_input("Answering the paper's questions..." if busy else f"Ask about {project.name}",
                             disabled=not documents or busy) or (None if busy else clicked)
    paper = project.question_paper(question) if question and status.ready else None
    if paper:
        st.session_state.pop("web_offer", None)
        save_message(project, "user", {"content": question}, question)
        if not paper.questions:
            have = project.paper_questions(paper.document)[0]
            save_message(project, "assistant", {"content": (
                f"{paper.document.filename} has no question {', '.join(map(str, paper.missing))}. Its questions are "
                f"numbered {have[0].number} to {have[-1].number}.")})
        else:
            chat = (project.id, st.session_state.chat_id)
            if demo:
                saved = st.session_state.demo_messages[chat]
                save = lambda message: saved.append({"role": "assistant", **message})  # noqa: E731
            else:
                save = lambda message: project.add_message(chat[1], "assistant", message)  # noqa: E731
            start_paper(project, paper, llm, chat, save)
        st.rerun()
    if question:
        st.session_state.pop("web_offer", None)
        st.session_state.asked = st.session_state.get("asked", 0) + 1
        with st.chat_message("user", avatar=AVATARS["user"]):
            st.markdown(no_images(question))
        save_message(project, "user", {"content": question}, question)
        with st.chat_message("assistant", avatar=AVATARS["assistant"]):
            message = answer(project, question, llm, status, history=chat_history(messages))
        save_message(project, "assistant", message)
        st.rerun()


# --- view: documents ------------------------------------------------------------------------------

def view_documents() -> None:
    if demo:
        st.info("This online demo uses sample documents. Run KnowledgeVault on your own computer to add your "
                "folders; they never leave it.", icon=":material/info:")
    else:
        folders = project.folders()
        st.markdown("#### Folders")
        st.caption("KnowledgeVault reads the folders you choose and keeps up with new and changed files. "
                   "Nothing is uploaded.")
        for folder in folders:
            left, right = st.columns([6, 1], vertical_alignment="center")
            left.markdown(f":material/folder: `{folder.path.replace('`', '')}`")
            if right.button("", icon=":material/close:", key=f"rm-folder-{folder.path}", type="tertiary",
                            help="Stop using this folder and remove what was indexed from it"):
                removed = project.remove_folder(folder.path)
                st.toast(f"Removed the folder and {removed} documents from {project.name}.", icon=":material/delete:")
                st.rerun()
        if folders:
            running = jobs().get(project.id)
            if st.button("Check for changes now", icon=":material/sync:",
                         disabled=bool(running and not running.finished)):
                start_sync(project)
                st.rerun()

        with st.container(border=True):
            st.markdown("**:material/create_new_folder: Add a folder**")
            if st.session_state.pop("clear-folder-path", False):
                st.session_state.pop("folder-path", None)  # before the box is drawn, so it really empties
            path_col, browse_col = st.columns([5, 1], vertical_alignment="bottom")
            if browse_col.button("Browse", key="browse"):
                picked = browse_for_folder()
                if picked:
                    st.session_state["folder-path"] = picked
            path = path_col.text_input("Folder", key="folder-path", placeholder=r"C:\Users\you\Documents\Thesis",
                                       label_visibility="collapsed").strip().strip('"')
            if path:
                # Scan once per folder, not on every click (ticking a box reruns the page).
                cached = st.session_state.get("preview")
                if not cached or cached[0] != (project.id, path):
                    try:
                        with st.spinner("Looking through the folder..."):
                            cached = ((project.id, path), project.preview(path), "")
                    except (ValueError, PermissionError) as error:
                        cached = ((project.id, path), None, str(error))
                    st.session_state.preview = cached
                report, problem = cached[1], cached[2]
                if problem:
                    st.error(problem, icon=":material/error:")
                if report:
                    minutes = report.estimated_seconds / 60
                    duration = "under a minute" if minutes < 1 else f"about {minutes:.0f} minutes"
                    st.markdown(f"**{report.summary()}** to index, {duration}.")
                    st.caption(":material/lock: Read on this computer only. Nothing leaves it.")
                    if report.skipped:
                        st.caption("Skipped: " + "; ".join(f"{n} {reason}" for reason, n in report.skipped.most_common()))
                    approved = []
                    if report.sensitive:
                        st.markdown(f":material/shield_person: **{len(report.sensitive)} "
                                    f"{'file looks' if len(report.sensitive) == 1 else 'files look'} personal.** "
                                    "Left out unless you tick them:")
                        for f in report.sensitive[:50]:
                            relative = str(f.path.relative_to(report.root))
                            if st.checkbox(relative, key=f"sensitive-{relative}"):
                                approved.append(relative)
                    if st.button("Index this folder", type="primary", icon=":material/check:",
                                 disabled=not (report.files or approved)):
                        project.add_folder(report.root, approved=approved)
                        st.session_state["clear-folder-path"] = True
                        st.session_state.pop("preview", None)
                        start_sync(project)
                        st.rerun()

        with st.expander(":material/upload_file: Or upload individual files"):
            for failed, text in st.session_state.pop("upload_notices", []):
                if failed:
                    st.error(text, icon=":material/error:")
                else:
                    st.success(text + " Ask about it in **Ask**.", icon=":material/check_circle:")
            uploads = st.file_uploader("Add documents", type=[e.lstrip(".") for e in SUPPORTED_EXTENSIONS],
                                       accept_multiple_files=True, label_visibility="collapsed", help=FORMATS)
            added = False
            for upload in uploads or []:
                if (project.id, upload.file_id) in st.session_state.processed_uploads:
                    continue
                with st.spinner(f"Reading {upload.name}..."):
                    result = project.add_bytes(upload.name, upload.getvalue())
                st.session_state.processed_uploads.add((project.id, upload.file_id))
                st.session_state.setdefault("upload_notices", []).append(
                    (result.status == "error", f"{upload.name}: {result.message}"))
                added = True
            if added:
                st.rerun()  # the whole page: the document count, the list below and the chat box all change

    st.markdown(f"#### Documents · {len(documents)}")
    if not documents:
        st.caption("None yet.")
        return
    search = st.text_input("Filter", placeholder="Filter by name", label_visibility="collapsed",
                           key=f"doc-filter-{project.id}") if len(documents) > 8 else ""
    shown = [d for d in documents if search.lower() in d.filename.lower()]
    box = st.container(height=420) if len(shown) > 10 else st.container()
    for document in shown:
        left, right = box.columns([8, 1], vertical_alignment="center")
        icon = FILE_ICONS.get(document.file_type, ":material/draft:")
        where = "sample document" if demo else document.path or "uploaded"
        left.markdown(f"{icon} {md_escape(document.filename)}  \n"
                      f"<span style='font-size:0.75rem;opacity:0.6'>{html.escape(where)} · {document.chunks} passage{'s' * (document.chunks != 1)}</span>",
                      unsafe_allow_html=True)
        if not demo and right.button("", icon=":material/delete:", type="tertiary", key=f"del-{document.id}",
                                     help=f"Remove {document.filename} from this project (the file itself stays)"):
            project.remove(document.id)
            st.rerun()


# --- view: dates ----------------------------------------------------------------------------------

def view_dates() -> None:
    st.markdown("#### Coming up")
    st.caption("Dates in the next 90 days, found in this project's documents. Found without a language model, "
               "so check the source before relying on one.")
    upcoming = project.upcoming()
    today = date.today()
    if not upcoming:
        every = project.dates()
        later = [d for d in every if d[0] > today]
        upcoming = later[:6] or every[-6:]  # the next dates after that, or else the most recent ones
        if not upcoming:
            st.caption("No dates found in this project's documents yet.")
            return
        st.caption("Nothing in the next 90 days. " + ("The next dates found:" if later else "The most recent dates found:"))
    groups: dict[tuple, list] = {}  # one card per date and document
    for when, fact in upcoming:
        groups.setdefault((when, fact.source), []).append(fact)
    for (when, source), found in groups.items():
        days = (when - today).days
        soon = ("today" if days == 0 else "tomorrow" if days == 1 else f"in {days} days" if days > 0
                else f"{-days} days ago")
        color = "red" if 0 <= days <= 14 else "orange" if 0 <= days <= 30 else "gray"
        with st.container(border=True):
            st.markdown(f"**{when:%d %B %Y}** :{color}-badge[{soon}]")
            for fact in found:
                st.markdown(md_escape(fact.sentence))
            places = sorted({f.location for f in found if f.location})
            st.caption(f"{FILE_ICONS.get(source.rsplit('.', 1)[-1], '')} {md_escape(source)}"
                       + (f", {md_escape(', '.join(places))}" if places else ""))


# --- view: settings -------------------------------------------------------------------------------

def view_settings() -> None:
    st.markdown("#### Language model")
    st.caption("Each project can use its own model. A local model keeps everything on this computer.")
    with st.container(border=True):
        choose_model(project)

    st.markdown("#### Web lookup")
    if demo:
        st.caption("Web lookup is off in the online demo.")
    else:
        key = f"web-toggle-{project.id}"
        st.session_state[key] = project.allow_web  # show what is saved, even if another window changed it
        st.toggle("Allow this project to search the web when I ask", key=key,
                  on_change=lambda: project.update_settings(allow_web=st.session_state[key]))
        st.caption("Off by default. When on, you can choose to search the web after an answer. You see and can edit "
                   "the search before it is sent, and only that search leaves this computer, never your documents. "
                   f"Search uses {web.default_provider().name}. To search the whole web, set KV_BRAVE_API_KEY "
                   "(Brave Search API) or KV_SEARXNG_URL (your own SearXNG server) in .env.")

    if not demo:
        st.markdown("#### Project")
        name_key = f"rename-{project.id}"

        def rename():
            try:
                project.rename(st.session_state[name_key])
            except ValueError as error:
                st.session_state["rename-error"] = str(error)

        st.session_state[name_key] = project.name
        st.text_input("Name", key=name_key, on_change=rename)
        if problem := st.session_state.pop("rename-error", ""):
            st.error(problem)
        with st.expander(":material/delete: Delete this project"):
            st.markdown(f"Removes **{md_escape(project.name)}**: its index, chats and settings. "
                        "Your files are not touched.")
            confirm = st.text_input("Type the project name to confirm", key=f"confirm-delete-{project.id}")
            if st.button("Delete project", type="primary", disabled=confirm.strip() != project.name):
                vault.delete_project(project)
                st.session_state.project_id = None
                st.session_state.chat_id = None
                st.rerun()


{"Ask": view_ask, "Documents": view_documents, "Dates": view_dates, "Settings": view_settings}[view]()
