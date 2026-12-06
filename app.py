"""KnowledgeVault web app. Run with: streamlit run app.py"""

import html
import re

import streamlit as st

from knowledge_vault import rag
from knowledge_vault.config import api_key_from_env
from knowledge_vault.llm import LLM, PROVIDERS, ModelConfig, Status
from knowledge_vault.loaders import SUPPORTED_EXTENSIONS
from knowledge_vault.store import SetupError
from knowledge_vault.vault import Vault

st.set_page_config(page_title="KnowledgeVault", page_icon=":material/menu_book:", layout="wide")

EXAMPLE_QUESTIONS = [
    "Who can approve a 25% discount?",
    "What service credit applies if uptime drops to 98%?",
    "Can I get a refund on an annual plan after two months?",
    "Where is EU customer data stored?",
    "What was net revenue retention in Q3?",
]

FILE_ICONS = {
    "pdf": ":material/picture_as_pdf:", "docx": ":material/description:", "pptx": ":material/slideshow:",
    "csv": ":material/table_chart:", "html": ":material/code:", "htm": ":material/code:",
    "md": ":material/article:", "markdown": ":material/article:", "txt": ":material/notes:",
}


@st.cache_resource(show_spinner="Loading the embedding model (first run downloads about 80 MB)...")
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


def choose_model() -> ModelConfig:
    """Sidebar controls to plug in any provider and model. Keys typed here live only in this browser session."""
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

    base_url = default_model.base_url if is_default else ""
    if spec.local or provider == "custom":
        base_url = st.text_input(
            "Base URL", value=base_url or spec.base_url, key=f"url-{provider}",
            placeholder="https://your-endpoint/v1", help="Any server that speaks the OpenAI chat completions API",
        ).strip()

    api_key = default_model.api_key if is_default else api_key_from_env(provider)
    if spec.needs_key or provider == "custom":
        typed = st.text_input(
            "API key", type="password", key=f"key-{provider}",
            placeholder="Using the key from your environment" if api_key else "Paste your API key",
            help="Used only for this browser session. Never written to disk."
                 + (f" Get one at {spec.key_url}" if spec.key_url else ""),
        ).strip()
        api_key = typed or api_key

    models, error = ([], "")
    if (base_url or spec.base_url) and (api_key or not spec.needs_key):
        models, error = fetch_models(provider, base_url, api_key)

    preferred = default_model.model if is_default else spec.default_model
    if f"{preferred}:latest" in models:
        preferred = f"{preferred}:latest"  # same model; don't list it twice
    elif models and preferred not in models and not spec.local:
        # A hosted provider's live list wins over our built-in suggestion, which may be retired.
        # (Local providers keep it, so the status can say e.g. "ollama pull llama3.2".)
        preferred = ""
    choices = list(dict.fromkeys(([preferred] if preferred else []) + models))
    model = st.selectbox(
        "Model", choices, index=0 if choices else None, key=f"model-{provider}", accept_new_options=True,
        placeholder="Type a model name", help="Pick from the provider's models, or type any model name",
    ) or ""
    if error:
        st.caption(f":material/error: Couldn't list models: {error}")
    elif models:
        st.caption(f"{len(models)} models available")

    return ModelConfig(provider, model, base_url, api_key)


# --- rendering helpers ---------------------------------------------------------------------------

def highlight_citations(text: str) -> str:
    """Make [1], [2] stand out in the answer."""
    return re.sub(r"\[(\d+(?:\s*,\s*\d+)*)\]", r"**[\1]**", text)


def render_passages(passages: list[rag.Passage], heading: str) -> None:
    if not passages:
        return
    st.caption(heading)
    for p in passages:
        with st.expander(f"[{p.number}]  {p.label}  ·  relevance {p.score:.2f}"):
            st.markdown(
                f"<div style='white-space:pre-wrap;font-size:0.9rem'>{html.escape(p.text)}</div>",
                unsafe_allow_html=True,
            )


def render_answer(message: dict) -> None:
    st.markdown(highlight_citations(message["content"]))
    if message.get("model"):
        st.caption(f"Answered by {message['model']}")
    if message.get("cited"):
        render_passages(message["cited"], "Sources cited in this answer")
    elif message.get("retrieved"):
        heading = ("Most relevant passages" if message.get("retrieval_only")
                   else "Passages the model was given (it did not cite a specific one)")
        render_passages(message["retrieved"], heading)


def answer_question(question: str, llm: LLM, status: Status) -> dict:
    if not status.ready:
        passages = vault.retrieve(question)
        text = ("No language model is connected, so here are the passages that best match your question."
                if passages else rag.NOT_FOUND)
        st.markdown(text)
        message = {"role": "assistant", "content": text, "retrieved": passages, "retrieval_only": True}
        render_passages(passages, "Most relevant passages")
        return message

    passages, tokens = vault.ask_stream(question, llm=llm)
    if tokens is None:
        st.markdown(rag.NOT_FOUND)
        return {"role": "assistant", "content": rag.NOT_FOUND}

    try:
        text = st.write_stream(tokens)
    except Exception as error:  # model went away mid-session, rate limit, bad key...
        text = f"The language model returned an error: {error}"
        st.error(text)
        render_passages(passages, "Most relevant passages")
        return {"role": "assistant", "content": text, "retrieved": passages, "retrieval_only": True}

    message = {"role": "assistant", "content": text, "cited": rag.cited(text, passages),
               "retrieved": [] if rag.is_refusal(text) else passages, "model": llm.label}
    if message["cited"]:
        render_passages(message["cited"], "Sources cited in this answer")
    elif message["retrieved"]:
        render_passages(passages, "Passages the model was given (it did not cite a specific one)")
    return message


# --- sidebar: model status and documents ----------------------------------------------------------

with st.sidebar:
    st.title(":material/menu_book: KnowledgeVault")
    st.caption("Ask questions about your own documents. Every answer cites the exact passage it used.")

    with st.expander("Language model", icon=":material/neurology:",
                     expanded=not check_model(default_model).ready):
        model_config = choose_model()
    llm = LLM(model_config)
    status = check_model(model_config)

    if status.ready:
        st.success(status.message, icon=":material/check_circle:")
    else:
        st.warning(status.message, icon=":material/warning:")
        st.caption("You can still add documents and search them; answers will show matching passages.")

    if demo:
        st.info("Demo mode: a fictional company's documents are preloaded. "
                "Run it locally to use your own files.", icon=":material/info:")
    else:
        uploads = st.file_uploader(
            "Add documents", type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS], accept_multiple_files=True
        )
        for upload in uploads or []:
            if upload.file_id in st.session_state.processed_uploads:
                continue
            with st.spinner(f"Reading {upload.name}..."):
                result = vault.add_bytes(upload.name, upload.getvalue())
            st.session_state.processed_uploads.add(upload.file_id)
            {"added": st.toast, "duplicate": st.toast}.get(result.status, st.error)(
                f"{upload.name}: {result.message}"
            )

    documents = vault.documents()
    st.subheader(f"Documents ({len(documents)})")

    if not documents:
        st.caption("Nothing here yet.")
    if not demo and not documents and st.button("Load sample documents", icon=":material/library_add:", width="stretch",
                              help="Eight documents from a fictional software company, in seven file formats"):
        with st.spinner("Indexing sample documents..."):
            results = vault.add_samples()
        added = sum(r.status == "added" for r in results)
        st.toast(f"Added {added} sample documents.")
        st.rerun()

    for document in documents:
        left, right = st.columns([5, 1], vertical_alignment="center")
        left.markdown(f"{FILE_ICONS.get(document.file_type, ':material/draft:')} {document.filename}  \n"
                      f"<span style='font-size:0.75rem;opacity:0.7'>{document.chunks} passages</span>",
                      unsafe_allow_html=True)
        if not demo and right.button(":material/delete:", key=f"del-{document.id}", help=f"Remove {document.filename}"):
            vault.remove(document.id)
            st.rerun()

    st.divider()
    st.caption("Supported: " + " ".join(SUPPORTED_EXTENSIONS))
    st.caption("[Source on GitHub](https://github.com/rahibchy/knowledge-vault)")


# --- main: chat -----------------------------------------------------------------------------------

st.header("Ask your documents")

if not documents:
    st.info("Add documents in the sidebar, or load the sample documents to try it out.", icon=":material/upload_file:")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])
        else:
            render_answer(message)

clicked = None
if documents and not st.session_state.messages:
    clicked = st.pills("Try one of these (they work on the sample documents):", EXAMPLE_QUESTIONS, key="example")

if st.session_state.messages and st.sidebar.button("Clear conversation", icon=":material/restart_alt:", width="stretch"):
    st.session_state.messages = []
    st.session_state.pop("example", None)
    st.rerun()

question = st.chat_input("Ask a question about your documents", disabled=not documents) or clicked

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        st.session_state.messages.append(answer_question(question, llm, status))
    st.rerun()
