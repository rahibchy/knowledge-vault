"""Command line: python -m knowledge_vault <command>

Projects keep their documents and chats apart. Most commands take --project NAME; with only one project,
it is used automatically.
"""

import argparse
import os
import sys
import textwrap
from dataclasses import replace
from pathlib import Path

from .llm import PROVIDERS
from .rag import NOT_FOUND, QUOTE_MIN_SCORE, best_lines, cited, finish, read_choice, unsupported_figures


def _print_answer(project, llm, question: str, history: list | None = None) -> None:
    status = llm.status()
    if not status.ready:
        print(f"\n(No language model available: {status.message})")
        print("Showing the best-matching passages instead.\n")
        passages = project.retrieve(question)
        if not passages:
            print(NOT_FOUND)
        for p in passages:
            print(f"[{p.number}] {p.label}  (relevance {p.score:.2f})")
            print(textwrap.indent(textwrap.shorten(p.text, 400), "    "))
        return

    paper = project.question_paper(question)
    if paper:
        _print_paper(project, llm, paper)
        return
    passages, tokens = project.ask_stream(question, llm=llm, history=history)
    for line, p in best_lines(question, passages, 1):  # quoted from the documents at once, before the model answers
        if p.origin == "document" and p.score >= QUOTE_MIN_SCORE:
            print(f'\n  "{line}"\n      ({p.label})')
    text = finish("".join(tokens), question, passages) if tokens is not None else NOT_FOUND
    print("\n" + text)
    if history is not None:
        history.append((question, text))
    sources = cited(text, passages)
    if sources:
        print("\nSources:")
        for p in sources:
            print(f"  [{p.number}] {p.label}")
    elif passages and text != NOT_FOUND:
        print("\n(The model cited no passage. Context it was given: "
              + ", ".join(sorted({p.label for p in passages})) + ")")
    odd = unsupported_figures(text, question, passages)
    if odd:
        print(f"\nCheck this answer: {', '.join(odd)} does not appear in the sources.")


def _print_paper(project, llm, paper) -> None:
    """ "Answer all the questions": each question of the paper on its own, the model's choice as it comes."""
    if not paper.questions:
        print(f"\n{paper.document.filename} has no question {', '.join(map(str, paper.missing))}.")
        return
    print(f"\n{paper.document.filename}: {len(paper.questions)} questions, one at a time. Check the answers: "
          "language models make mistakes, most of all with arithmetic and logic puzzles.")
    pictures = []
    for item in paper.questions:
        if item.is_picture:
            pictures.append(item.number)
            continue
        working = "".join(project.solve_stream(item, llm))
        choice = read_choice(working, item)
        shown = f"({choice}) {item.options.get(choice, '')}" if choice and item.options else choice or "not sure"
        print(f"{item.number}. {shown}".rstrip(), flush=True)
    if pictures:
        print(f"Not answered: {', '.join(map(str, pictures))} (pictures; only a document's text can be read).")
    if paper.missing:
        print(f"Not in the paper: question {', '.join(map(str, paper.missing))}.")


def _choose_project(vault, name: str | None):
    if name:
        return vault.project(name)
    projects = vault.projects()
    if len(projects) == 1:
        return projects[0]
    if not projects:
        raise KeyError("There are no projects yet. Create one: python -m knowledge_vault project new \"My project\"")
    raise KeyError("Several projects exist; choose one with --project. Projects: "
                   + ", ".join(p.name for p in projects))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m knowledge_vault", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provider", choices=list(PROVIDERS), help="language model provider (default: KV_LLM_PROVIDER or ollama)")
    parser.add_argument("--model", help="model name, e.g. gemma3:4b, claude-opus-5-5, gpt-4.1-mini")
    parser.add_argument("--base-url", help="API base URL (for 'custom' or a non-default local port)")
    parser.add_argument("--project", "-p", help="project name (needed when there is more than one)")
    commands = parser.add_subparsers(dest="command", required=True)

    project_cmd = commands.add_parser("project", help="create, list, rename or delete projects")
    project_sub = project_cmd.add_subparsers(dest="action", required=True)
    project_sub.add_parser("list", help="list projects")
    new = project_sub.add_parser("new", help="create a project")
    new.add_argument("name")
    delete = project_sub.add_parser("delete", help="delete a project (your files are not touched)")
    delete.add_argument("name")

    folder = commands.add_parser("folder", help="add, list or remove a project's folders")
    folder_sub = folder.add_subparsers(dest="action", required=True)
    folder_sub.add_parser("list", help="list the project's folders")
    folder_add = folder_sub.add_parser("add", help="preview a folder, then add it after you confirm")
    folder_add.add_argument("path")
    folder_add.add_argument("--yes", action="store_true", help="don't ask for confirmation")
    folder_add.add_argument("--include-personal", action="store_true",
                            help="also index files whose names look personal (passport, bank statement, ...)")
    folder_remove = folder_sub.add_parser("remove", help="forget a folder and what was indexed from it")
    folder_remove.add_argument("path")

    commands.add_parser("sync", help="index new and changed files in the project's folders")
    add = commands.add_parser("add", help="add individual files to a project")
    add.add_argument("files", nargs="+")
    commands.add_parser("samples", help="create the two sample projects")
    commands.add_parser("list", help="list the project's documents")
    remove = commands.add_parser("remove", help="remove a document by id (see 'list')")
    remove.add_argument("document_id")
    commands.add_parser("dates", help="dates coming up in the next 90 days, found in the project's documents")
    ask = commands.add_parser("ask", help="ask one question")
    ask.add_argument("question", nargs="+")
    commands.add_parser("chat", help="ask questions until you type 'exit'")
    commands.add_parser("status", help="check the language model connection")
    commands.add_parser("models", help="list the models the provider offers")

    args = parser.parse_args(argv)

    from .config import api_key_from_env, load_settings
    from .llm import LLM

    settings = load_settings()
    model = settings.model
    if args.provider and args.provider != model.provider:
        # A different provider: start from its defaults. API keys come from the environment, never the command line.
        model = replace(model, provider=args.provider, model=PROVIDERS[args.provider].default_model,
                        base_url="", api_key=api_key_from_env(args.provider))
    model = replace(model, model=args.model or model.model, base_url=args.base_url or model.base_url)
    explicit_model = bool(args.provider or args.model or args.base_url)

    if args.command == "models":
        try:
            print("\n".join(LLM(model).list_models()) or "(none)")
            return 0
        except Exception as error:
            print(f"Could not list models: {error}")
            return 1
    if args.command == "status":
        status = LLM(model).status()
        print(status.message)
        return 0 if status.ready else 1

    from .store import SetupError
    from .vault import Vault  # imported here so --help is instant

    try:
        vault = Vault(replace(settings, model=model))
    except SetupError as error:
        print(f"Setup problem: {error}")
        return 2

    if args.command == "project":
        if args.action == "list":
            for p in vault.projects():
                print(f"{p.name:<30} {len(p.documents()):>5} documents  {len(p.folders())} folders"
                      + ("  web lookup on" if p.allow_web else ""))
            if not vault.projects():
                print("No projects yet. Try: python -m knowledge_vault samples")
        elif args.action == "new":
            try:
                print(f"Created project '{vault.create_project(args.name).name}'.")
            except ValueError as error:
                print(error)
                return 1
        else:
            try:
                project = vault.project(args.name)
            except KeyError as error:
                print(error.args[0])
                return 1
            vault.delete_project(project)
            print(f"Deleted project '{project.name}'. Your files were not touched.")
        return 0

    if args.command == "samples":
        for project in vault.add_sample_projects():
            print(f" + {project.name}: {len(project.documents())} documents")
        return 0

    try:
        project = _choose_project(vault, args.project)
    except KeyError as error:
        print(error.args[0])
        return 1

    if args.command == "folder":
        if args.action == "list":
            for f in project.folders():
                print(f.path)
            if not project.folders():
                print("No folders yet. Add one: python -m knowledge_vault folder add PATH")
            return 0
        if args.action == "remove":
            typed = os.path.normcase(Path(args.path.strip().strip('"')).expanduser().resolve())
            stored = next((f.path for f in project.folders() if os.path.normcase(f.path) == typed), None)
            if stored is None:
                print(f"'{args.path}' is not a folder of this project. See: folder list")
                return 1
            print(f"Removed the folder and {project.remove_folder(stored)} documents indexed from it.")
            return 0
        try:
            report = project.preview(args.path)
        except (ValueError, PermissionError) as error:
            print(error)
            return 1
        print(f"{report.root}\n  {report.summary()}, about {report.estimated_seconds / 60:.0f} min to index")
        for reason, count in report.skipped.most_common():
            print(f"  skipped: {count} {reason}")
        if report.sensitive:
            verb = "included" if args.include_personal else "left out (use --include-personal to index them)"
            print(f"  {len(report.sensitive)} files look personal and will be {verb}:")
            for f in report.sensitive[:10]:
                print(f"    {f.path.relative_to(report.root)}")
        if not args.yes and input("Index this folder? Nothing leaves this computer. [y/N] ").strip().lower() != "y":
            print("Cancelled.")
            return 1
        project.add_folder(report.root, approve_all=args.include_personal)
        args.command = "sync"

    if args.command == "sync":
        def progress(done, total, name):
            if name:
                print(f"\r  {done + 1}/{total} {name[:50]:<50}", end="", flush=True)
        result = project.sync(progress)
        print(f"\r{project.name}: {result.summary()}{' ' * 30}")
        for name, message in result.errors:
            print(f"  ! {name}: {message}")
        return 0

    if args.command == "add":
        results = [project.add_file(path) for path in args.files]
        for r in results:
            mark = {"added": "+", "duplicate": "=", "error": "!"}[r.status]
            print(f" {mark} {r.filename}: {r.message}")
        return 1 if any(r.status == "error" for r in results) else 0

    if args.command == "list":
        docs = project.documents()
        if not docs:
            print(f"'{project.name}' has no documents yet. Add a folder: python -m knowledge_vault folder add PATH")
        for d in docs:
            print(f"{d.id}  {d.filename:<40} {d.chunks:>4} passages")
        return 0

    if args.command == "remove":
        project.remove(args.document_id)
        print("Removed.")
        return 0

    if args.command == "dates":
        upcoming = project.upcoming()
        if not upcoming:
            print("No dates in the next 90 days.")
        for when, fact in upcoming:
            print(f"{when:%d %b %Y}  {fact.sentence}\n             ({fact.source}{', ' + fact.location if fact.location else ''})")
        return 0

    llm = LLM(model if explicit_model else project.model_config())
    if args.command == "ask":
        _print_answer(project, llm, " ".join(args.question))
        return 0

    print(f"Ask about the documents in '{project.name}'. Type 'exit' to quit.")
    history: list[tuple[str, str]] = []  # follow-ups ("and on Growth?") build on the questions before them
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"exit", "quit"}:
            break
        if question:
            _print_answer(project, llm, question, history)
    return 0


if __name__ == "__main__":
    sys.exit(main())
