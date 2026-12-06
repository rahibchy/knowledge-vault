"""KnowledgeVault web app. Run with: streamlit run app.py"""

import html
import re

import streamlit as st

from knowledge_vault import rag
from knowledge_vault.config import api_key_from_env
from knowledge_vault.llm import LLM, PROVIDERS, ModelConfig, Status
from knowledge_vault.loaders import SUPPORTED_EXTENSIONS
from knowledge_vault.store import SetupError
from knowledge_vault.vault import SAMPLES_DIR, Vault

st.set_page_config(page_title="KnowledgeVault", page_icon=":material/menu_book:", layout="centered")

EXAMPLE_QUESTIONS = [
    "Who can approve a 25% discount?",
    "What service credit applies if uptime drops to 98%?",
    "Can I get a refund on an annual plan after two months?",
    "Where is EU customer data stored?",
    "What was net revenue retention in Q3?",
]
SAMPLE_FILES = {p.name for p in SAMPLES_DIR.iterdir()} if SAMPLES_DIR.is_dir() else set()
FORMATS = "PDF, Word, PowerPoint, HTML, Markdown, CSV and text files"
AVATARS = {"user": ":material/person:", "assistant": ":material/menu_book:"}

FILE_ICONS = {
    "pdf": ":material/picture_as_pdf:", "docx": ":material/description:", "pptx": ":material/slideshow:",
    "csv": ":material/table_chart:", "html": ":material/code:", "htm": ":material/code:",
    "md": ":material/article:", "markdown": ":material/article:", "txt": ":material/notes:",
}


@st.cache_resource(show_spinner="Loading the embedding model (the first run downloads about 80 MB)...")
def get_vault() -> Vault:
    vault = Vault()
    if vault.settings.demo_mode and not vault.documents():
        vault.add_samples()
    return vault


@st.cache_data(ttl=60, show_spinner=False)
def fetch_models(provider: str, base_url: str, api_key: str) -> tuple[list[str], str]:
    """The provider's live model list, or an error message. Cached briefly so reruns stay fast."""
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
default_model = vault.settings.model

st.session_state.setdefault("messages", [])
st.session_state.setdefault("processed_uploads", set())
st.session_state.setdefault("editing", False)


# --- small helpers --------------------------------------------------------------------------------

def md_escape(text: str) -> str:
    """Show file names literally, even if they contain Markdown characters."""
    return re.sub(r"([\\`*_\[\]<>#|~$])", r"\\\1", text)


def highlight_citations(text: str) -> str:
    """Show [1] and [1, 2] as small badges so citations stand out from the text."""
    return re.sub(r"\[(\d+(?:\s*,\s*\d+)*)\]", r" :blue-badge[\1]", text)


def match_strength(score: float) -> str:
    return "strong match" if score >= 0.55 else "good match" if score >= 0.40 else "weak match"


# --- model settings -------------------------------------------------------------------------------

def choose_model() -> ModelConfig:
    """Controls to plug in any provider and model. Keys typed here live only in this browser session."""
    # In the hosted demo, only hosted providers: the server can't reach a visitor's local model,
    # and arbitrary URLs would let visitors make the server call any address.
    options = [p for p in PROVIDERS if not demo or (not PROVIDERS[p].local and p != "custom")]
    if default_model.provider not in options:
        options.insert(0, default_model.provider)

    provider = st.selectbox(
        "Provider", options, index=options.index(default_model.provider),
        format_func=lambda p: PROVIDERS[p].label if p in PROVIDERS else p, key="provider",
    )
    spec = PROVIDERS.get(provider, PROVIDERS["custom"])
    is_default = provider == default_model.provider

    api_key = default_model.api_key if is_default else api_key_from_env(provider)
    if spec.needs_key or provider == "custom":
        typed = st.text_input(
            "API key", type="password", key=f"key-{provider}",
            placeholder="Using the key from your environment" if api_key else "Paste your API key",
            help="Kept for this browser session only. Never written to disk."
                 + (f" Get one at {spec.key_url}" if spec.key_url else ""),
        ).strip()
        api_key = typed or api_key

    base_url = default_model.base_url if is_default else ""
    if provider == "custom" or (spec.local and st.toggle(
            "Use a different server address", key=f"custom-url-{provider}",
            value=bool(base_url and base_url != spec.base_url))):
        base_url = st.text_input(
            "Server address", value=base_url or spec.base_url, key=f"url-{provider}",
            placeholder="https://your-endpoint/v1", help="Any server that speaks the OpenAI chat completions API",
        ).strip()

    models, error = ([], "")
    if (base_url or spec.base_url) and (api_key or not spec.needs_key):
        models, error = fetch_models(provider, base_url, api_key)

    preferred = default_model.model if is_default else spec.default_model
    if f"{preferred}:latest" in models:
        preferred = f"{preferred}:latest"  # same model; don't list it twice
    elif models and preferred not in models and not spec.local:
        # A hosted provider's live list wins over our built-in suggestion, which may be retired.
        # (Local providers keep it, so the status can say e.g. "ollama pull gemma3:4b".)
        preferred = ""
    choices = list(dict.fromkeys(([preferred] if preferred else []) + models))
    model = st.selectbox(
        "Model", choices, index=0 if choices else None, key=f"model-{provider}", accept_new_options=True,
        placeholder="Type a model name", help="Pick from the list, or type any model name the provider offers",
    ) or ""

    config = ModelConfig(provider, model, base_url, api_key)
    status = check_model(config)
    if status.ready:
        st.success(status.message, icon=":material/check_circle:")
        if error:  # e.g. a hosted provider rejected the key while listing models
            st.caption(f":material/error: Couldn't load the model list: {error}")
    else:
        st.warning(status.message, icon=":material/warning:")  # already says how to fix it
    return config


# --- documents ------------------------------------------------------------------------------------

def upload_box(key: str, label_visibility: str = "visible") -> None:
    uploads = st.file_uploader(
        "Add documents", type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS], accept_multiple_files=True,
        key=key, label_visibility=label_visibility, help=FORMATS,
    )
    for upload in uploads or []:
        if upload.file_id in st.session_state.processed_uploads:
            continue
        with st.spinner(f"Reading {upload.name}..."):
            result = vault.add_bytes(upload.name, upload.getvalue())
        st.session_state.processed_uploads.add(upload.file_id)
        icon = {"added": ":material/check_circle:", "duplicate": ":material/content_copy:"}.get(result.status)
        if icon:
            st.toast(f"{upload.name}: {result.message}", icon=icon)
        else:
            st.error(f"{upload.name}: {result.message}", icon=":material/error:")


def load_samples() -> None:
    with st.spinner("Indexing the sample documents..."):
        results = vault.add_samples()
    st.toast(f"Added {sum(r.status == 'added' for r in results)} sample documents.", icon=":material/check_circle:")


def toggle_editing() -> None:
    st.session_state.editing = not st.session_state.editing


def document_list(documents) -> None:
    editing = st.session_state.editing and not demo
    box = st.container(height=380) if len(documents) > 9 else st.container()
    for document in documents:
        icon = FILE_ICONS.get(document.file_type, ":material/draft:")
        line = (f"{icon} {md_escape(document.filename)}  \n"
                f"<span style='font-size:0.75rem;opacity:0.6'>{document.chunks} passages</span>")
        if not editing:
            box.markdown(line, unsafe_allow_html=True)
            continue
        left, right = box.columns([6, 1], vertical_alignment="center")
        left.markdown(line, unsafe_allow_html=True)
        if right.button("", icon=":material/delete:", type="tertiary", key=f"del-{document.id}",
                        help=f"Remove {document.filename}"):
            vault.remove(document.id)
            st.toast(f"Removed {document.filename}", icon=":material/delete:")
            st.rerun()


# --- answers --------------------------------------------------------------------------------------

def render_passages(passages: list[rag.Passage], open_first: bool = False) -> None:
    for i, p in enumerate(passages):
        label = f"**[{p.number}]** {md_escape(p.label)} :gray[· {match_strength(p.score)}]"
        with st.expander(label, expanded=open_first and i == 0):
            st.markdown(
                f"<div style='white-space:pre-wrap;font-size:0.9rem'>{html.escape(p.text)}</div>",
                unsafe_allow_html=True,
            )


def render_search_only(passages: list[rag.Passage]) -> None:
    st.markdown("**Best-matching passages**")
    st.caption("No language model is connected, so here are the passages that match your question best. "
               "Connect one under **Model settings** in the sidebar to get a written answer.")
    render_passages(passages, open_first=True)


def render_answer(message: dict) -> None:
    if message.get("retrieval_only") and message.get("retrieved"):
        if message.get("error"):
            st.error(message["content"], icon=":material/error:")
        render_search_only(message["retrieved"])
        return
    st.markdown(highlight_citations(message["content"]))
    if message.get("cited"):
        st.caption("Sources")
        render_passages(message["cited"])
    elif message.get("retrieved"):
        st.caption("The model didn't cite a specific passage. It was given these:")
        render_passages(message["retrieved"])
    if message.get("model"):
        st.caption(f":material/neurology: Answered by {message['model']}")


def answer_question(question: str, llm: LLM, status: Status) -> dict:
    """Answer in the open chat bubble and return the message to keep in the history."""
    if not status.ready:
        passages = vault.retrieve(question)
        message = ({"role": "assistant", "content": "", "retrieved": passages, "retrieval_only": True}
                   if passages else {"role": "assistant", "content": rag.NOT_FOUND})
        render_answer(message)
        return message

    passages, tokens = vault.ask_stream(question, llm=llm)
    if tokens is None:
        message = {"role": "assistant", "content": rag.NOT_FOUND}
        render_answer(message)
        return message

    try:
        text = st.write_stream(tokens)
    except Exception as error:  # model went away mid-session, rate limit, bad key...
        message = {"role": "assistant", "content": f"The language model returned an error: {error}",
                   "retrieved": passages, "retrieval_only": True, "error": True}
        render_answer(message)
        return message

    message = {"role": "assistant", "content": text, "cited": rag.cited(text, passages),
               "retrieved": [] if rag.is_refusal(text) else passages, "model": llm.label}
    if message["cited"]:
        st.caption("Sources")
        render_passages(message["cited"])
    elif message["retrieved"]:
        st.caption("The model didn't cite a specific passage. It was given these:")
        render_passages(message["retrieved"])
    st.caption(f":material/neurology: Answered by {llm.label}")
    return message


# --- sidebar: setup (model, documents) ------------------------------------------------------------

with st.sidebar:
    st.markdown("### :material/menu_book: KnowledgeVault")
    st.caption("Answers from your own documents, with the source of every fact.")

    st.caption("**LANGUAGE MODEL**")
    with st.container(border=True):
        summary = st.container()  # filled in after the settings below decide the model
        with st.popover("Model settings", icon=":material/tune:", width="stretch"):
            model_config = choose_model()
        llm = LLM(model_config)
        status = check_model(model_config)
        with summary:
            if status.ready:
                st.badge("Connected", icon=":material/check:", color="green")
                provider_label = PROVIDERS[model_config.provider].label if model_config.provider in PROVIDERS else ""
                st.markdown(f"**{md_escape(model_config.model)}**  \n:gray[{provider_label}]")
            else:
                st.badge("Search only", icon=":material/search:", color="orange")
                st.caption("Connect a model to get written answers. Until then you get the matching passages.")

    documents = vault.documents()
    st.space("small")
    header, action = st.columns([3, 1], vertical_alignment="center")
    header.caption(f"**DOCUMENTS · {len(documents)}**")
    if documents and not demo:
        action.button("Done" if st.session_state.editing else "Edit", type="tertiary",
                      on_click=toggle_editing, key="edit-documents")
    if demo:
        st.info("Demo: a fictional company's documents are preloaded. Run it on your machine to use your own.",
                icon=":material/info:")
    elif documents:
        upload_box("upload-sidebar", label_visibility="collapsed")
    document_list(documents)

    st.space("medium")
    st.caption("[Source code on GitHub](https://github.com/rahibchy/knowledge-vault)")


# --- main: ask ------------------------------------------------------------------------------------

title, clear = st.columns([4, 1], vertical_alignment="bottom")
title.title("Ask your documents")
if st.session_state.messages and clear.button("New chat", icon=":material/add_comment:", type="tertiary"):
    st.session_state.messages = []
    st.session_state.pop("example", None)
    st.rerun()

if documents:
    answered_by = f"answers by **{md_escape(model_config.model)}**" if status.ready else "search only, no model connected"
    st.caption(f"Searching {len(documents)} document{'s' * (len(documents) != 1)} · {answered_by}")

if not documents:
    with st.container(border=True):
        st.markdown("#### :material/upload_file: Start by adding documents")
        st.markdown("Upload your own files, or try eight sample documents from a fictional software company.")
        st.caption(f"Reads {FORMATS}.")
        if st.button("Try the sample documents", type="primary", icon=":material/library_add:"):
            load_samples()
            st.rerun()
        if not demo:
            upload_box("upload-main")

for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
        if message["role"] == "user":
            st.markdown(message["content"])
        else:
            render_answer(message)

clicked = None
if documents and not st.session_state.messages and SAMPLE_FILES & {d.filename for d in documents}:
    clicked = st.pills("Try asking", EXAMPLE_QUESTIONS, key="example")

question = st.chat_input("Ask a question about your documents", disabled=not documents) or clicked

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(question)
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        st.session_state.messages.append(answer_question(question, llm, status))
    st.rerun()
