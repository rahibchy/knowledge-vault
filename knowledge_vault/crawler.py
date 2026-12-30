"""Find the documents in a folder the user chose, skipping what should never be read.

Nothing is read here: scan() only lists files, so the user can see what would be indexed and approve it first.
"""

import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .loaders import SUPPORTED_EXTENSIONS

MAX_FILE_BYTES = 50 * 1024 * 1024

# Folders that hold programs, caches, version control or secrets, not documents.
SKIPPED_FOLDERS = {
    ".git", ".svn", ".hg", "node_modules", "__pycache__", ".venv", "venv", "env", "site-packages", ".tox",
    ".cache", ".idea", ".vscode", ".ssh", ".gnupg", ".aws", ".azure", ".kube", ".docker",
    "appdata", "program files", "program files (x86)", "programdata", "windows", "$recycle.bin",
    "system volume information", "library", "dist", "build", "target", ".next", ".nuxt",
}
# Files that hold secrets: never indexed, not even with approval.
SECRET_FILES = re.compile(
    r"^(\.env(\..*)?|.*\.(pem|key|p12|pfx|kdbx|keychain|gpg|asc)|id_(rsa|dsa|ecdsa|ed25519)(\.pub)?|"
    r".*(credentials?|secrets?)(?![a-z]).*|.*password.*)$", re.I)  # "aws-credentials", not "secretary"
# Names that suggest personal records: listed in the preview and left out unless the user ticks them.
# Short names count only when no letter or digit touches them: "_" separates words in file names.
SENSITIVE_NAMES = re.compile(
    r"passport|driv(er'?s|ing)[ _-]?licen[cs]e|(?<![a-z0-9])id[ _-]?card|national[ _-]?id|social[ _-]?security|"
    r"(?<![a-z0-9])(ssn|p60|w-?2)(?![a-z0-9])|"
    r"bank[ _-]?statement|credit[ _-]?card|medical|diagnos|prescription|health[ _-]?record|lab[ _-]?result|"
    r"tax[ _-]?return|payslip|pay[ _-]?stub|salary|birth[ _-]?certificate", re.I)

# Rough estimates for the preview (a laptop CPU); real speed depends on the files.
SECONDS_PER_FILE = 0.4    # reading and splitting
SECONDS_PER_MB = 3.0      # embedding the text


@dataclass
class FoundFile:
    path: Path
    size: int
    mtime: float


@dataclass
class ScanReport:
    root: Path
    files: list[FoundFile] = field(default_factory=list)
    sensitive: list[FoundFile] = field(default_factory=list)  # included only if the user approves them
    by_type: Counter = field(default_factory=Counter)
    skipped: Counter = field(default_factory=Counter)          # reason -> count
    total_bytes: int = 0

    @property
    def estimated_seconds(self) -> float:
        """For the files that will be indexed (personal-looking ones only add a little if approved)."""
        return len(self.files) * SECONDS_PER_FILE + (self.total_bytes / 1e6) * SECONDS_PER_MB

    def summary(self) -> str:
        kinds = ", ".join(f"{n} {ext.lstrip('.').upper()}" for ext, n in self.by_type.most_common())
        noun = "document" if len(self.files) == 1 else "documents"
        return f"{len(self.files)} {noun}" + (f" ({kinds})" if kinds else "")


def _is_link(path: Path) -> bool:
    try:
        return path.is_symlink() or os.path.isjunction(path)
    except (OSError, AttributeError):
        return False


def scan(root: str | Path, excluded: list[str] | None = None) -> ScanReport:
    """List the documents under root. Links and junctions are not followed, so a scan can't leave the folder."""
    root = Path(str(root).strip().strip('"')).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Folder not found: {root}")
    excluded_set = {str(Path(e)) for e in excluded or []}
    report = ScanReport(root)

    for current, dirs, names in os.walk(root, followlinks=False):
        current_path = Path(current)
        kept = []
        for d in dirs:
            child = current_path / d
            if d.startswith(".") or d.lower() in SKIPPED_FOLDERS:
                report.skipped["program, hidden or system folders"] += 1
            elif _is_link(child):
                report.skipped["links to other folders"] += 1
            elif str(child.relative_to(root)) in excluded_set:
                report.skipped["excluded by you"] += 1
            else:
                kept.append(d)
        dirs[:] = sorted(kept)

        for name in sorted(names):
            path = current_path / name
            relative = str(path.relative_to(root))
            if name.startswith((".", "~$")) and not SECRET_FILES.match(name):
                report.skipped["hidden or temporary files"] += 1
                continue
            if SECRET_FILES.match(name):
                report.skipped["files that may hold passwords or keys"] += 1
                continue
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                report.skipped["other file types"] += 1
                continue
            if relative in excluded_set or _is_link(path):
                report.skipped["excluded by you"] += 1
                continue
            try:
                stat = path.stat()
            except OSError:
                report.skipped["unreadable"] += 1
                continue
            if stat.st_size > MAX_FILE_BYTES:
                report.skipped["larger than 50 MB"] += 1
                continue
            found = FoundFile(path, stat.st_size, stat.st_mtime)
            if SENSITIVE_NAMES.search(name):
                report.sensitive.append(found)
            else:
                report.files.append(found)
                report.by_type[path.suffix.lower()] += 1
                report.total_bytes += stat.st_size
    return report
