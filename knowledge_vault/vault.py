"""The vault and its projects: the core the CLI and the web app both use.

A Vault holds projects. Each project has its own folders, documents, search index, chats and settings, and a
question asked in one project only ever searches that project.
"""

import hashlib
import re
import uuid
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path, PurePath

from chromadb.errors import ChromaError

from . import crawler, facts, loaders, rag, web
from .config import Settings, load_settings
from .llm import LLM, SOLVE_MAX_TOKENS, ModelConfig
from .storage import Database, DocumentRecord, FileRecord, FolderRecord, ProjectRecord, now
from .store import (CHUNK_SIZE, CachedEmbedder, cosine, Embedder, MiniLMEmbedder, VectorStore, build_chunks,
                    embedding_text, location)

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
SAMPLE_PROJECTS = {  # project name -> folder of sample documents
    "Home (sample)": SAMPLES_DIR / "home",
    "Lumen Desk (sample)": SAMPLES_DIR / "work",
}
CANDIDATES = 10  # passages each search method proposes before fusion
WEB_CANDIDATES = 40  # web passages embedded per question
SUMMARY_CHARS = 3000  # text read for a summary: about 10 to 15 seconds on a laptop CPU


@dataclass
class ImportResult:
    filename: str
    status: str  # "added", "duplicate" or "error"
    message: str
    chunks: int = 0


@dataclass
class SyncReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: int = 0
    errors: list[tuple[str, str]] = field(default_factory=list)

    def summary(self) -> str:
        parts = [f"{len(self.added)} added", f"{len(self.updated)} updated", f"{len(self.removed)} removed"]
        if self.errors:
            parts.append(f"{len(self.errors)} could not be read")
        return ", ".join(parts) + f", {self.unchanged} unchanged"


@dataclass
class Answer:
    text: str
    cited: list[rag.Passage] = field(default_factory=list)      # passages the answer cites with [n]
    retrieved: list[rag.Passage] = field(default_factory=list)  # everything the model was shown


Progress = Callable[[int, int, str], None]  # (done, total, current file name)


class Vault:
    def __init__(self, settings: Settings | None = None, embedder: Embedder | None = None, llm=None):
        self.settings = settings or load_settings()
        self.db = Database(self.settings.data_dir / "library.db")
        self.vectors = VectorStore(self.settings.data_dir / "vectors")
        self.embedder = CachedEmbedder(embedder or MiniLMEmbedder(), self.db)
        self.llm = llm or LLM(self.settings.model)  # default model; a project or a call can choose another

    # --- projects --------------------------------------------------------------------------------

    def projects(self) -> list["Project"]:
        return [Project(self, record) for record in self.db.projects()]

    def project(self, name_or_id: str) -> "Project":
        records = self.db.projects()
        for record in records:
            if name_or_id in (record.id, record.name) or name_or_id.lower() == record.name.lower():
                return Project(self, record)
        starts = [r for r in records if r.name.lower().startswith(name_or_id.lower().strip())]
        if len(starts) == 1 and name_or_id.strip():  # "home" finds "Home (sample)"
            return Project(self, starts[0])
        raise KeyError(f"No project called '{name_or_id}'.")

    def create_project(self, name: str) -> "Project":
        name = " ".join(name.split())
        if not name:
            raise ValueError("Give the project a name.")
        if any(p.name.lower() == name.lower() for p in self.db.projects()):
            raise ValueError(f"There is already a project called '{name}'.")
        record = ProjectRecord(uuid.uuid4().hex[:12], name, now(), {"allow_web": False})
        self.db.add_project(record)
        return Project(self, record)

    def delete_project(self, project: "Project") -> None:
        """Removes the project's index, documents, chats and settings. The user's own files are not touched."""
        self.vectors.drop(project.id)
        self.db.delete_project(project.id)

    def add_sample_projects(self) -> list["Project"]:
        made = []
        for name, folder in SAMPLE_PROJECTS.items():
            if not folder.is_dir():
                continue
            try:
                project = self.project(name)
            except KeyError:
                project = self.create_project(name)
            if not project.documents():
                project.add_folder(folder, approve_all=True)
                project.sync()
            made.append(project)
        return made


class Project:
    def __init__(self, vault: Vault, record: ProjectRecord):
        self.vault, self.record = vault, record
        self.index = vault.vectors.index(record.id)

    id = property(lambda self: self.record.id)
    name = property(lambda self: self.record.name)
    settings = property(lambda self: self.record.settings)

    def __eq__(self, other):
        return isinstance(other, Project) and other.id == self.id

    def rename(self, name: str) -> None:
        name = " ".join(name.split())
        if name and name != self.name:
            if any(p.name.lower() == name.lower() and p.id != self.id for p in self.vault.db.projects()):
                raise ValueError(f"There is already a project called '{name}'.")
            self.vault.db.update_project(self.id, name=name)
            self.record.name = name

    def update_settings(self, **changes) -> None:
        # Read them again: another window may have changed them since this object was made.
        saved = next((r.settings for r in self.vault.db.projects() if r.id == self.id), self.record.settings)
        self.record.settings = {**saved, **changes}
        self.vault.db.update_project(self.id, settings=self.record.settings)

    @property
    def allow_web(self) -> bool:
        return bool(self.settings.get("allow_web")) and not self.vault.settings.demo_mode

    def model_config(self) -> ModelConfig:
        """The project's own model if it chose one, otherwise the vault default. API keys are never stored."""
        chosen = self.settings.get("model")
        if not chosen:
            return self.vault.settings.model
        from .config import api_key_from_env
        default = self.vault.settings.model
        key = default.api_key if chosen["provider"] == default.provider else api_key_from_env(chosen["provider"])
        return ModelConfig(chosen["provider"], chosen.get("model", ""), chosen.get("base_url", ""), key)

    # --- documents -------------------------------------------------------------------------------

    def documents(self) -> list[DocumentRecord]:
        """Files that share a name are shown with as much of their folder as tells them apart ("2025/lease.txt")."""
        documents = self.vault.db.documents(self.id)
        count = Counter(d.filename.lower() for d in documents)
        shown = []
        for d in documents:
            if d.path and count[d.filename.lower()] > 1:
                parts = Path(d.path).parts
                others = [Path(o.path).parts for o in documents
                          if o.path and o.id != d.id and o.filename.lower() == d.filename.lower()]
                length = 2
                while length < len(parts) and any(o[-length:] == parts[-length:] for o in others):
                    length += 1
                d = replace(d, filename="/".join(parts[-length:]))
            shown.append(d)
        return shown

    def _names(self) -> dict[str, str]:
        return {d.id: d.filename for d in self.documents()}

    def _index_bytes(self, filename: str, data: bytes, path: str = "") -> ImportResult:
        filename = PurePath(filename).name
        content_hash = hashlib.sha256(data).hexdigest()
        existing = self.vault.db.document_by_hash(self.id, content_hash)
        if existing:
            return ImportResult(filename, "duplicate", f"Same content as {existing.filename}.")

        document_id = content_hash[:16]
        try:
            sections = loaders.load(filename, data)
            if not sections:
                raise ValueError("No text could be extracted (is it a scanned image?).")
            chunks = build_chunks(sections, document_id, filename)
            vectors = self.vault.embedder([embedding_text(c) for c in chunks])
            found_facts = facts.extract(sections, filename, location)

            # Index first, record second: if indexing fails nothing is recorded, so the import can be retried.
            self.index.add(chunks, vectors)
            try:
                self.vault.db.add_document(self.id, DocumentRecord(
                    id=document_id, filename=filename, file_type=PurePath(filename).suffix.lower().lstrip("."),
                    size_bytes=len(data), chunks=len(chunks), content_hash=content_hash, added_at=now(), path=path,
                ), [(c.id, f"{filename}\n{c.text}") for c in chunks], found_facts)
            except Exception:
                if not self.vault.db.document_by_hash(self.id, content_hash):
                    self.index.delete(document_id)  # never leave passages the catalog doesn't know about
                raise
        except Exception as error:
            twin = self.vault.db.document_by_hash(self.id, content_hash)
            if twin:  # the same file was imported at the same moment, and that import won
                return ImportResult(filename, "duplicate", f"Same content as {twin.filename}.")
            return ImportResult(filename, "error", str(error) or error.__class__.__name__)
        return ImportResult(filename, "added", f"Added {len(chunks)} passages.", len(chunks))

    def add_bytes(self, filename: str, data: bytes) -> ImportResult:
        """An uploaded file. It stays until removed by hand; folder syncs never remove it."""
        return self._index_bytes(filename, data)

    def add_file(self, path: str | Path) -> ImportResult:
        path = Path(str(path).strip().strip('"')).expanduser().resolve()
        if not path.is_file():
            return ImportResult(path.name, "error", f"File not found: {path}")
        data = path.read_bytes()
        result = self._index_bytes(path.name, data, str(path))
        if result.status != "error":  # an edited file replaces what was indexed from it before
            current = hashlib.sha256(data).hexdigest()
            for old in self.vault.db.documents(self.id):
                if old.path == str(path) and old.content_hash != current:
                    self.vault.db.remove_file(self.id, str(path))
                    self._release(old)
        return result

    def remove(self, document_id: str) -> None:
        """The user removed a document. Its files are left out of their folders from now on, or the next
        sync would bring it back. Adding the folder again includes them again."""
        paths = [Path(p) for p, record in self.vault.db.files(self.id).items() if record.document_id == document_id]
        for folder in self.folders():
            inside = {str(p.relative_to(folder.path)) for p in paths if p.is_relative_to(folder.path)}
            if inside:
                self.vault.db.set_excluded(self.id, folder.path, sorted(inside.union(folder.excluded)))
        self._drop(document_id)

    def _drop(self, document_id: str) -> None:
        # Vectors first: if this fails the document is still listed and the user can try again.
        self.index.delete(document_id)
        self.vault.db.remove_document(self.id, document_id)

    # --- folders ---------------------------------------------------------------------------------

    def folders(self) -> list[FolderRecord]:
        return self.vault.db.folders(self.id)

    def preview(self, path: str | Path) -> crawler.ScanReport:
        """What adding this folder would index. Reads nothing."""
        if self.vault.settings.demo_mode:
            raise PermissionError("Folders can't be added in the online demo.")
        return crawler.scan(path)

    def add_folder(self, path: str | Path, approved: list[str] | None = None, excluded: list[str] | None = None,
                   approve_all: bool = False) -> FolderRecord:
        """Remember an approved folder. `approved` lists personal-looking files (relative paths) the user ticked."""
        if self.vault.settings.demo_mode and Path(path).resolve() not in {f.resolve() for f in SAMPLE_PROJECTS.values()}:
            raise PermissionError("Folders can't be added in the online demo.")
        report = crawler.scan(path, excluded)
        if approve_all:
            approved = [str(f.path.relative_to(report.root)) for f in report.sensitive]
        self.vault.db.add_folder(self.id, str(report.root), excluded or [], approved or [])
        return next(f for f in self.folders() if f.path == str(report.root))

    def remove_folder(self, path: str) -> int:
        """Forget a folder and everything indexed from it. Returns the number of documents removed."""
        self.vault.db.remove_folder(self.id, path)
        root = Path(path)
        gone = {p: record for p, record in self.vault.db.files(self.id).items()
                if Path(p).is_relative_to(root) and not self._inside_other_folder(Path(p))}
        return self._forget_files(gone, root)

    def _inside_other_folder(self, path: Path) -> bool:
        return any(path.is_relative_to(Path(f.path)) for f in self.folders())

    def _forget_files(self, gone: dict[str, FileRecord], removed_folder: Path | None = None) -> int:
        """Forget files that are no longer there (or changed). Returns how many documents went with them."""
        for path in gone:  # all of them first, so none is picked as a surviving copy
            self.vault.db.remove_file(self.id, path)
        removed = 0
        for path, record in gone.items():
            document = next((d for d in self.vault.db.documents(self.id) if d.id == record.document_id), None)
            if not document or not document.path:  # nothing was indexed, or an upload: only the user removes those
                continue
            if document.path == path:
                removed += self._release(document)
            elif not self.vault.db.files_using(self.id, document.id):
                # A file added by hand, outside every folder, stays when a folder's copy of it goes.
                owner = Path(document.path)
                if self._inside_other_folder(owner) or (removed_folder and owner.is_relative_to(removed_folder)):
                    self._drop(document.id)
                    removed += 1
        return removed

    def _release(self, document: DocumentRecord) -> int:
        """The file a document is named after is gone or has changed. If another file holds the same content,
        index it under that file's name; if none is left, drop it. Returns 1 if the document went away."""
        copies = {p: r for p, r in self.vault.db.files(self.id).items() if r.document_id == document.id}
        for path in sorted(copies):
            try:
                data = Path(path).read_bytes()
            except OSError:
                continue
            if hashlib.sha256(data).hexdigest() == document.content_hash:
                break
        else:
            if copies:  # none can be read as it was: keep the document, a later sync settles it
                return 0
            self._drop(document.id)
            return 1
        self._drop(document.id)
        if self._index_bytes(Path(path).name, data, path).status != "added":
            return 1  # the copies are unrecorded now, so the next sync reads them again
        for other, record in copies.items():
            self.vault.db.put_file(self.id, replace(record, status="indexed" if other == path else "duplicate",
                                                    message=""))
        return 0

    def sync(self, progress: Progress | None = None) -> SyncReport:
        """Bring the index up to date with the project's folders: new and changed files are indexed,
        deleted ones removed. Unchanged files (same size and modification time) are skipped without reading."""
        report = SyncReport()
        known = self.vault.db.files(self.id)
        wanted: dict[str, crawler.FoundFile] = {}
        for folder in self.folders():
            try:
                scan = crawler.scan(folder.path, folder.excluded)
            except ValueError:  # folder was moved or deleted: keep what we have rather than wiping the project
                wanted.update({p: crawler.FoundFile(Path(p), r.size, r.mtime) for p, r in known.items()
                               if Path(p).is_relative_to(Path(folder.path))})
                continue
            approved = set(folder.approved)
            for found in scan.files + [f for f in scan.sensitive if str(f.path.relative_to(scan.root)) in approved]:
                wanted[str(found.path)] = found

        gone = {p: record for p, record in known.items() if p not in wanted}
        self._forget_files(gone)
        report.removed += [Path(p).name for p in gone]
        known = self.vault.db.files(self.id)
        # Indexes written by earlier versions can name a document after a file that is gone or now holds something else.
        for document in self.vault.db.documents(self.id):
            row = known.get(document.path)
            renamed = row and row.document_id and row.document_id != document.id
            deleted = (document.path and not row and not Path(document.path).exists()
                       and self.vault.db.files_using(self.id, document.id))  # none use one added by hand
            if renamed or deleted:
                self._release(document)
        known = self.vault.db.files(self.id)

        todo = [f for p, f in wanted.items() if not (p in known and known[p].mtime == f.mtime and known[p].size == f.size
                                                       and known[p].status != "error")]
        report.unchanged = len(wanted) - len(todo)
        for done, found in enumerate(todo):
            path = str(found.path)
            if progress:
                progress(done, len(todo), found.path.name)
            try:
                data = found.path.read_bytes()
            except OSError as error:
                report.errors.append((found.path.name, str(error)))
                continue
            content_hash = hashlib.sha256(data).hexdigest()
            previous = known.get(path)
            if previous and previous.content_hash == content_hash and previous.status != "error":
                self.vault.db.put_file(self.id, FileRecord(path, found.mtime, found.size, content_hash,
                                                           previous.document_id, previous.status, previous.message))
                report.unchanged += 1
                continue
            if previous:  # content changed: drop the old version first
                self._forget_files({path: previous})
            result = self._index_bytes(found.path.name, data, path)
            document = self.vault.db.document_by_hash(self.id, content_hash)
            status = {"added": "indexed", "duplicate": "duplicate"}.get(result.status, "error")
            self.vault.db.put_file(self.id, FileRecord(path, found.mtime, found.size, content_hash,
                                                       document.id if document else "", status, result.message))
            if result.status == "error":
                report.errors.append((found.path.name, result.message))
            elif result.status == "added":
                (report.updated if previous else report.added).append(found.path.name)
        if progress:
            progress(len(todo), len(todo), "")
        return report

    # --- dates -----------------------------------------------------------------------------------

    def dates(self) -> list[tuple[date, "facts.Fact"]]:
        """Every date found in this project's documents, oldest first."""
        names = self._names()
        return [(date.fromisoformat(f.value), replace(f, source=names.get(f.document_id, f.source)))
                for f in self.vault.db.facts(self.id, "date")]

    def upcoming(self, today: date | None = None, days: int = 90) -> list[tuple[date, "facts.Fact"]]:
        """Dates in the next `days` days found in this project's documents, soonest first."""
        today = today or date.today()
        return [(when, fact) for when, fact in self.dates() if 0 <= (when - today).days <= days]

    # --- chats -----------------------------------------------------------------------------------

    def chats(self):
        return self.vault.db.chats(self.id)

    def new_chat(self, title: str) -> int:
        return self.vault.db.add_chat(self.id, title[:80])

    def messages(self, chat_id: int) -> list[dict]:
        self._check_chat(chat_id)
        return self.vault.db.messages(chat_id)

    def add_message(self, chat_id: int, role: str, payload: dict) -> None:
        self._check_chat(chat_id)
        self.vault.db.add_message(chat_id, role, payload)

    def _check_chat(self, chat_id: int) -> None:
        if self.vault.db.chat_project(chat_id) != self.id:
            raise KeyError("That chat belongs to another project.")

    def delete_chat(self, chat_id: int) -> None:
        self._check_chat(chat_id)
        self.vault.db.delete_chat(chat_id)

    # --- questions -------------------------------------------------------------------------------

    def retrieve(self, question: str, k: int | None = None) -> list[rag.Passage]:
        """Hybrid search in this project only: meaning (vectors) and exact words (BM25), fused."""
        try:
            return self._search(question, k)
        except (ChromaError, AttributeError):  # a passage that is gone comes back with no metadata
            # The command line added or removed files while the app was open: read the index from disk again.
            self.index = self.vault.vectors.reopen(self.id)
            return self._search(question, k)

    def _search(self, question: str, k: int | None) -> list[rag.Passage]:
        if self.index.count() == 0:
            return []
        vector = self.vault.embedder.query(question)
        vector_hits = self.index.search(vector, CANDIDATES)
        keyword_ids = self.vault.db.keyword_search(self.id, rag.keyword_query(question), CANDIDATES)
        seen = {h.id for h in vector_hits}
        keyword_hits = {h.id: h for h in vector_hits if h.id in keyword_ids}
        keyword_hits.update({h.id: h for h in self.index.get([i for i in keyword_ids if i not in seen], vector)})
        ordered_keyword_hits = [keyword_hits[i] for i in keyword_ids if i in keyword_hits]
        names = self._names()
        for hit in [*vector_hits, *ordered_keyword_hits]:
            name = names.get(hit.metadata.get("document_id"), hit.metadata.get("source", "unknown"))
            hit.metadata = {**hit.metadata, "source": name}
        return rag.fuse(vector_hits, ordered_keyword_hits, question, k or self.vault.settings.top_k,
                        self.vault.settings.min_relevance)

    def ask(self, question: str, llm=None, extra: list[rag.Passage] | None = None,
            history: list[tuple[str, str]] | None = None) -> Answer:
        passages, tokens = self.ask_stream(question, llm, extra, history)
        if tokens is None:
            return Answer(rag.NOT_FOUND)
        text = rag.finish("".join(tokens), question, passages)
        return Answer(text, rag.cited(text, passages), passages)

    def ask_stream(self, question: str, llm=None, extra: list[rag.Passage] | None = None,
                   history: list[tuple[str, str]] | None = None) -> tuple[list[rag.Passage], Iterator[str] | None]:
        """Passages now, answer tokens as they arrive (None if nothing relevant was found).
        `extra` adds passages from elsewhere (the web), numbered after the documents' own. `history` holds the
        chat's earlier (question, answer) pairs, so a follow-up like "what about on Growth?" can be answered."""
        llm = llm or self.vault.llm
        if not extra and (document := self.summary_document(question)):
            passages = self.document_passages(document)
            if passages:
                return passages, llm.stream(rag.build_summary_prompt(document.filename, passages))
        earlier = rag.follow_up_context(question, history or [])
        passages = self.retrieve(f"{earlier} {question}" if earlier else question)
        if not passages and history and rag.may_refer_back(question):
            # "Is it fixed for the whole term?" finds nothing alone, so "it" points to the chat before it. (A question
            # with "it" that finds passages alone, like "How much does it cost to add an agent?", stands alone.)
            earlier = rag.follow_up_context(question, history, refers_back=True)
            passages = self.retrieve(f"{earlier} {question}")
        for p in extra or []:
            passages.append(rag.Passage(len(passages) + 1, p.text, p.source, p.where, p.score, p.origin, p.url))
        if not passages:  # nothing relevant: say so without calling the model or inventing sources
            return [], None
        return passages, llm.stream(rag.build_prompt(question, passages, earlier))

    # --- question papers: "answer all the questions" ---------------------------------------------

    def question_paper(self, question: str) -> "Paper | None":
        """For "answer all the questions" or "solve question 12": the paper and the questions asked for. None if
        the question asks no such thing, or no document has numbered questions (then it is answered as usual)."""
        wanted = rag.paper_task(question)
        if wanted is None:
            return None
        documents = sorted(self.documents(), key=lambda d: d.added_at, reverse=True)  # newest first
        named = rag.named_document(question, [(d.id, d.filename) for d in documents], rag.PAPER_WORDS)
        papers = [(d, *self.paper_questions(d)) for d in documents]
        papers = [p for p in papers if p[1]]
        if not papers:
            return None
        chosen = next((p for p in papers if p[0].id == named), papers[0])  # named, or else the newest paper
        document, questions, places = chosen
        have = {q.number for q in questions}
        last = rag.last_questions(question)
        asked = questions[-last:] if last else [q for q in questions if not wanted or q.number in wanted]
        return Paper(document, asked, places,
                     [n for n in wanted if n not in have],
                     [p[0].filename for p in papers if p is not chosen] if chosen[0].id != named else [])

    def paper_questions(self, document: DocumentRecord) -> tuple[list[rag.PaperQuestion], dict[int, str]]:
        """A document's numbered questions (none if it isn't a test or worksheet), and where each one is."""
        key = (self.id, document.id, document.content_hash)
        if key not in _PAPERS:
            text, marks = self.document_text(document)
            questions = rag.paper_questions(text)
            places = {q.number: location(next(m for at, m in reversed(marks) if at <= q.start)) for q in questions}
            _PAPERS[key] = (questions, places)
        return _PAPERS[key]

    def document_text(self, document: DocumentRecord) -> tuple[str, list[tuple[int, dict]]]:
        """A document's whole text in order, and where each passage of it starts (with its page or section)."""
        parts, marks, previous, offset = [], [], "", 0
        for text, metadata in self.index.read([f"{document.id}:{i}" for i in range(document.chunks)]):
            shown = _without_overlap(previous, text)
            previous = text
            marks.append((offset, metadata))
            parts.append(shown)
            offset += len(shown) + 1
        return "\n".join(parts), marks

    def solve_stream(self, item: rag.PaperQuestion, llm=None) -> Iterator[str]:
        """The model's working for one question of a paper, ending in its answer."""
        return (llm or self.vault.llm).stream(rag.solve_prompt(item), system=rag.SOLVE_SYSTEM,
                                              max_tokens=SOLVE_MAX_TOKENS)

    # --- summaries -------------------------------------------------------------------------------

    def summary_document(self, question: str) -> DocumentRecord | None:
        """The document a "summarize my tax letter" request names, if it names exactly one."""
        documents = self.documents()
        target = rag.summary_target(question, [(d.id, d.filename) for d in documents])
        return next((d for d in documents if d.id == target), None)

    def document_passages(self, document: DocumentRecord, budget: int = SUMMARY_CHARS) -> list[rag.Passage]:
        """A document's text in order, for a summary. A long one is sampled evenly from start to end, so the
        summary covers all of it within what a laptop reads in a few seconds."""
        texts = self.index.read([f"{document.id}:{i}" for i in range(document.chunks)])
        if not texts:
            return []
        count = max(1, budget // CHUNK_SIZE)
        if sum(len(t) for t, _ in texts) > budget and len(texts) > count:
            step = (len(texts) - 1) / max(1, count - 1)
            texts = [texts[round(i * step)] for i in range(count)] if count > 1 else texts[:1]
        passages, previous = [], ""
        for text, metadata in texts:
            shown = _without_overlap(previous, text)
            previous = text
            passages.append(rag.Passage(len(passages) + 1, shown, document.filename, location(metadata), 1.0))
        return passages

    # --- the web (optional) ----------------------------------------------------------------------

    def web_passages(self, query: str, question: str, provider: web.SearchProvider | None = None,
                     pages: int = 3, k: int = 3) -> list[rag.Passage]:
        """Search the web for `query` (which the user has seen and approved) and return the best passages for
        `question`. Only the query leaves the machine."""
        if not self.allow_web:
            raise PermissionError("Web lookup is off for this project. Turn it on in the project's settings.")
        provider = provider or web.default_provider()
        summaries, candidates, fetched = [], [], 0
        for result in provider.search(query, pages * 2):
            if fetched >= pages:
                break
            page = web.fetch(result)
            if page is None:
                continue
            fetched += 1
            # The result's own summary (an article's opening paragraphs, where the main facts are) always gets a
            # chance, as one passage. Page passages that only repeat it are dropped.
            text = web.summary(result.snippet)
            known = web.sentences(text)
            if text:
                summaries.append((text, page))
            for chunk in build_chunks(loaders.load_html(page.html), "web", web.domain(page.url)):
                chunk_sentences = web.sentences(chunk.text)
                if not chunk_sentences or len(chunk_sentences & known) * 2 < len(chunk_sentences):
                    candidates.append((web.clean_text(chunk.text), page))
        if not candidates and not summaries:
            return []
        # A long page has hundreds of passages. Embed only those that share words with the question.
        words = set(rag.terms(question)) | set(rag.terms(query))
        candidates.sort(key=lambda c: len(words & set(rag.terms(c[0]))), reverse=True)
        candidates = summaries + candidates[:WEB_CANDIDATES]
        query_vector = self.vault.embedder.query(question)
        vectors = self.vault.embedder.uncached([text for text, _ in candidates])  # web text is not kept
        scored = sorted(zip((cosine(query_vector, v) for v in vectors), candidates), key=lambda x: x[0], reverse=True)
        picked, per_page = [], {}
        for score, (text, page) in scored:
            if score < self.vault.settings.min_relevance or per_page.get(page.url, 0) >= 2:
                continue
            per_page[page.url] = per_page.get(page.url, 0) + 1
            picked.append(rag.Passage(len(picked) + 1, text, web.domain(page.url), re.sub(r"\s+", " ", page.title)[:80],
                                      round(score, 4), "web", page.url))
            if len(picked) == k:
                break
        return picked

    def save_web_page(self, passage: rag.Passage) -> ImportResult:
        """Keep a web page in this project, so it can be answered from offline later."""
        page = web.fetch(web.SearchResult(passage.where, passage.url, ""))
        if page is None:
            return ImportResult(passage.source, "error", "The page could not be downloaded again.")
        name = re.sub(r"[^\w.-]+", "-", f"{web.domain(page.url)}-{passage.where}")[:80].strip("-") + ".html"
        return self.add_bytes(name, page.html)


_PAPERS: dict = {}   # (project, document, content) -> its parsed questions: parsing a long paper takes a moment


@dataclass
class Paper:
    document: DocumentRecord
    questions: list[rag.PaperQuestion]   # the ones asked for, in order
    places: dict[int, str]               # question number -> "page 3"
    missing: list[int]                   # numbers asked for that the paper doesn't have
    others: list[str]                    # other documents with questions, when the choice was a guess


def _without_overlap(previous: str, text: str) -> str:
    """Neighbouring passages share up to CHUNK_OVERLAP characters. Don't make the model read them twice."""
    for size in range(min(len(previous), len(text), 300), 20, -1):
        if previous.endswith(text[:size]):
            return text[size:].lstrip()
    return text
