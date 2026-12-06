"""Command line: python -m knowledge_vault <command>"""

import argparse
import sys
import textwrap
from dataclasses import replace

from .llm import PROVIDERS
from .rag import NOT_FOUND


def _print_answer(vault, question: str) -> None:
    status = vault.llm.status()
    if not status.ready:
        print(f"\n(No language model available: {status.message})")
        print("Showing the most relevant passages instead.\n")
        passages = vault.retrieve(question)
        if not passages:
            print(NOT_FOUND)
        for p in passages:
            print(f"[{p.number}] {p.label}  (relevance {p.score:.2f})")
            print(textwrap.indent(textwrap.shorten(p.text, 400), "    "))
        return

    answer = vault.ask(question)
    print("\n" + answer.text)
    if answer.cited:
        print("\nSources:")
        for p in answer.cited:
            print(f"  [{p.number}] {p.label}")
    elif answer.retrieved and answer.text != NOT_FOUND:
        print("\n(The model cited no passage. Context it was given: "
              + ", ".join(sorted({p.label for p in answer.retrieved})) + ")")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m knowledge_vault", description=__doc__)
    parser.add_argument("--provider", choices=list(PROVIDERS), help="language model provider (default: KV_LLM_PROVIDER or ollama)")
    parser.add_argument("--model", help="model name, e.g. gemma3:4b, claude-opus-5-5, gpt-4.1-mini")
    parser.add_argument("--base-url", help="API base URL (for 'custom' or a non-default local port)")
    commands = parser.add_subparsers(dest="command", required=True)

    add = commands.add_parser("add", help="add one or more files")
    add.add_argument("files", nargs="+")
    commands.add_parser("samples", help="add the bundled sample documents")
    commands.add_parser("list", help="list documents in the vault")
    remove = commands.add_parser("remove", help="remove a document by id (see 'list')")
    remove.add_argument("document_id")
    ask = commands.add_parser("ask", help="ask one question")
    ask.add_argument("question", nargs="+")
    commands.add_parser("chat", help="ask questions until you type 'exit'")
    commands.add_parser("status", help="check the language model connection")
    commands.add_parser("models", help="list the models the provider offers")

    args = parser.parse_args(argv)

    from .config import api_key_from_env, load_settings
    from .llm import LLM
    from .vault import Vault  # imported here so --help is instant

    settings = load_settings()
    model = settings.model
    if args.provider and args.provider != model.provider:
        # A different provider: start from its defaults. API keys come from the environment, never the command line.
        model = replace(model, provider=args.provider, model=PROVIDERS[args.provider].default_model,
                        base_url="", api_key=api_key_from_env(args.provider))
    model = replace(model, model=args.model or model.model, base_url=args.base_url or model.base_url)

    if args.command == "models":
        try:
            print("\n".join(LLM(model).list_models()) or "(none)")
            return 0
        except Exception as error:
            print(f"Could not list models: {error}")
            return 1

    from .store import SetupError

    try:
        vault = Vault(replace(settings, model=model))
    except SetupError as error:
        print(f"Setup problem: {error}")
        return 2

    if args.command in {"add", "samples"}:
        results = vault.add_files(args.files) if args.command == "add" else vault.add_samples()
        for r in results:
            mark = {"added": "+", "duplicate": "=", "error": "!"}[r.status]
            print(f" {mark} {r.filename}: {r.message}")
        return 1 if any(r.status == "error" for r in results) else 0

    if args.command == "list":
        docs = vault.documents()
        if not docs:
            print("The vault is empty. Try: python -m knowledge_vault samples")
        for d in docs:
            print(f"{d.id}  {d.filename:<40} {d.chunks:>4} passages  added {d.added_at}")
        return 0

    if args.command == "remove":
        vault.remove(args.document_id)
        print("Removed.")
        return 0

    if args.command == "status":
        status = vault.llm.status()
        print(status.message)
        return 0 if status.ready else 1

    if args.command == "ask":
        _print_answer(vault, " ".join(args.question))
        return 0

    print("Ask about your documents. Type 'exit' to quit.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"exit", "quit"}:
            break
        if question:
            _print_answer(vault, question)
    return 0


if __name__ == "__main__":
    sys.exit(main())
