"""
ci/validate_public_tree.py -- Standard-library-only validator for the public
showcase content of this repository (or a given subtree of it).

Used by:
  - the private publishing workflow, before anything is staged for publish;
  - this repository's own public CI workflow;
  - local manual checks.

Usage:
    python ci/validate_public_tree.py <path-to-public-tree>

Examples:
    python ci/validate_public_tree.py .
    python public-demo/ci/validate_public_tree.py public-demo

Exit code 0 means the tree passed all checks.
Exit code 1 means at least one real violation was found (see report).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MiB -- see report for rationale.
MAX_TOTAL_SIZE_BYTES = 50 * 1024 * 1024  # 50 MiB -- budget for the whole public tree.

REQUIRED_FILES = [
    "README.md",
    "LICENSE",
    "SECURITY.md",
    "requirements-demo.txt",
    ".env.demo.example",
    "demo/check_demo_auth.py",
    "demo/send_10_transactions.py",
    "demo/synthetic_transaction_example.json",
    "docs/architecture.md",
    "docs/demo-guide.md",
    "docs/ci-cd.md",
    "docs/security-boundary.md",
    ".github/workflows/ci.yml",
    # Mode 1 -- standalone demo API (self-contained, no private dependency).
    "src/fraud_demo/__init__.py",
    "src/fraud_demo/api.py",
    "src/fraud_demo/schemas.py",
    "src/fraud_demo/engine.py",
    "src/fraud_demo/settings.py",
    "src/fraud_demo/synthetic_data.py",
    "tests/test_demo_engine.py",
    "tests/test_demo_api.py",
    "scripts/run_demo.ps1",
]

# Any file under the public tree must be one of REQUIRED_FILES, another
# root-level entry in ALLOWED_TOP_LEVEL_ENTRIES, or live under one of these
# prefixes. Anything else is flagged by check_strict_whitelist below.
ALLOWED_TOP_LEVEL_ENTRIES = {
    "README.md",
    "LICENSE",
    "SECURITY.md",
    "requirements-demo.txt",
    ".env.demo.example",
    ".gitignore",
}
ALLOWED_DIR_PREFIXES = (
    "demo/",
    "docs/",
    "screenshots/",
    "tests/",
    "ci/",
    ".github/",
    "src/fraud_demo/",
    "scripts/",
)

DISALLOWED_EXTENSIONS = {
    ".pkl", ".pt", ".pth", ".ckpt", ".h5", ".hdf5", ".joblib", ".onnx",
    ".safetensors", ".npz", ".npy", ".csv", ".parquet", ".feather",
    ".sqlite", ".sqlite3", ".db", ".pem", ".key", ".p12", ".pfx",
}

ALLOWED_ENV_FILENAME = ".env.demo.example"

IGNORED_DIR_NAMES = {
    ".git", "__pycache__", ".pytest_cache", ".venv", "venv", "htmlcov",
}

TEXT_SUFFIXES = {
    ".py", ".md", ".txt", ".json", ".yml", ".yaml", ".cfg", ".ini",
    ".toml", ".gitignore", ".ps1",
}

# Well-known extensionless filenames that must also be content-scanned
# (LICENSE in particular -- see the self-test below for why this matters).
EXTENSIONLESS_TEXT_FILENAMES = {
    "LICENSE", "SECURITY", "NOTICE", "AUTHORS", "CONTRIBUTORS",
}

# LICENSE legitimately and permanently contains the real copyright holder's
# name (see the "Copyright (c) ... " line) -- that is expected, not a leak,
# and is exempted from the personal-identifier check only. It is NOT
# exempted from check_secrets, check_local_paths, check_academic_terms, or
# check_private_repo_refs: a forbidden term placed in LICENSE still fails
# the validator (see _self_test_license_is_scanned).
PERSONAL_IDENTIFIER_EXEMPT_FILES = {"LICENSE"}

ACADEMIC_TERMS = [
    "ENSIT", "thesis", "mémoire", "memoire", "PFE", "soutenance", "paper",
    "manuscript", "journal", "reviewer", "SciencePG", "IJDSA", "DSEJ",
    "Springer", "université", "university", "laboratoire", "laboratory",
    "academic", "student project", "final year project", "CITEF",
]

# Personal identifiers tied to the private author/submission -- must never
# appear in the public tree, independent of the academic-terms check above.
PERSONAL_IDENTIFIER_PATTERNS = [
    ("Manuscript ID", re.compile(r"\b3671281\b")),
    ("Author full name", re.compile(r"\bKarim[\s_.\-]+Bettaieb\b", re.IGNORECASE)),
    ("Author name (surname-first)", re.compile(r"\bBettaieb[\s_.\-]+Karim\b", re.IGNORECASE)),
    ("Author name (initial form)", re.compile(r"\bK\.?\s?Bettaieb\b", re.IGNORECASE)),
    ("Author email-derived handle", re.compile(r"\bbettaiebkariim\b", re.IGNORECASE)),
]

SECRET_PATTERNS = [
    ("GitHub PAT (fine-grained)", re.compile(r"github_pat_[A-Za-z0-9_]+")),
    ("GitHub token (ghp_)", re.compile(r"\bghp_[A-Za-z0-9]{20,}")),
    ("GitHub token (gho_)", re.compile(r"\bgho_[A-Za-z0-9]{20,}")),
    ("GitHub token (ghu_)", re.compile(r"\bghu_[A-Za-z0-9]{20,}")),
    ("GitHub token (ghs_)", re.compile(r"\bghs_[A-Za-z0-9]{20,}")),
    ("GitHub token (ghr_)", re.compile(r"\bghr_[A-Za-z0-9]{20,}")),
    ("PEM private key header", re.compile(r"-----BEGIN (RSA )?PRIVATE KEY-----")),
    ("Plausible AWS access key ID", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Anthropic API key", re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{20,}")),
    ("Generic sk- style API key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
]

BEARER_RE = re.compile(r"Authorization:\s*Bearer\s+(\S+)", re.IGNORECASE)
ASSIGNMENT_PATTERNS = [
    ("password assigned a value", re.compile(r"\bpassword\b\s*[:=]\s*(\S+)", re.IGNORECASE)),
    ("api_key assigned a value", re.compile(r"\bapi[_-]?key\b\s*[:=]\s*(\S+)", re.IGNORECASE)),
    ("secret assigned a value", re.compile(r"\bsecret\b\s*[:=]\s*(\S+)", re.IGNORECASE)),
]

KNOWN_SAFE_ENV_VARS_RE = re.compile(
    r"^\s*FRAUD_DEMO_(API_KEY|TOKEN)\s*=", re.IGNORECASE
)

PLACEHOLDER_HINTS = (
    "replace", "change_me", "change-me", "changeme", "example", "xxx",
    "your-", "<", "{", "$", "provided by", "not for production",
    "dev-only", "(optional)",
)

LOCAL_PATH_PATTERNS = [
    ("Windows user path", re.compile(r"C:\\Users\\", re.IGNORECASE)),
    ("Local home path", re.compile(r"/home/karim\b")),
    ("file:// URL", re.compile(r"file://")),
    ("Private IP (10.x)", re.compile(r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")),
    ("Private IP (192.168.x)", re.compile(r"\b192\.168\.\d{1,3}\.\d{1,3}\b")),
    ("Private IP (172.16-31.x)", re.compile(r"\b172\.(1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}\b")),
]

LOCALHOST_RE = re.compile(r"localhost:\d+", re.IGNORECASE)

PRIVATE_REPO_RE = re.compile(r"karim9191804/fraud_detection(?!-demo)\b")

# This validator's own source code necessarily contains the literal patterns
# it looks for (word lists, path fragments, a private-repo name regex). It is
# exempted from the content-based checks below to avoid self-matching --
# required-file, extension, env-file, size, and secret-pattern checks still
# apply to it normally.
SELF_RELATIVE_PATH = "ci/validate_public_tree.py"


def _is_self(rel: str) -> bool:
    return rel.replace("\\", "/") == SELF_RELATIVE_PATH


def is_placeholder_value(value: str) -> bool:
    lowered = value.lower()
    return any(hint in lowered for hint in PLACEHOLDER_HINTS)


def mask(value: str) -> str:
    value = value.strip("\"'")
    if len(value) <= 6:
        return "*" * len(value)
    return value[:4] + "…" + f"({len(value)} chars)"


class Violation:
    def __init__(self, category: str, path: str, line: int | None, detail: str):
        self.category = category
        self.path = path
        self.line = line
        self.detail = detail

    def __str__(self) -> str:
        loc = f"{self.path}:{self.line}" if self.line else self.path
        return f"[{self.category}] {loc} -- {self.detail}"


def iter_files(root: Path):
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in IGNORED_DIR_NAMES for part in path.parts):
            continue
        yield path


def read_text_lines(path: Path) -> list[str] | None:
    if (
        path.suffix.lower() not in TEXT_SUFFIXES
        and path.name != ".gitignore"
        and path.name not in EXTENSIONLESS_TEXT_FILENAMES
    ):
        return None
    try:
        return path.read_text(encoding="utf-8", errors="strict").splitlines()
    except (UnicodeDecodeError, OSError):
        return None


def check_required_files(root: Path) -> list[Violation]:
    violations = []
    for rel in REQUIRED_FILES:
        if not (root / rel).is_file():
            violations.append(Violation("missing-required-file", rel, None, "required file is missing"))
    return violations


def check_disallowed_extensions(files: list[Path], root: Path) -> list[Violation]:
    violations = []
    for path in files:
        if path.suffix.lower() in DISALLOWED_EXTENSIONS:
            rel = path.relative_to(root)
            violations.append(Violation("disallowed-extension", str(rel), None, f"extension '{path.suffix}' is not allowed in the public tree"))
    return violations


def check_env_files(files: list[Path], root: Path) -> list[Violation]:
    violations = []
    for path in files:
        name = path.name
        if name == ALLOWED_ENV_FILENAME:
            continue
        if name == ".env" or name.startswith(".env."):
            rel = path.relative_to(root)
            violations.append(Violation("disallowed-env-file", str(rel), None, "only '.env.demo.example' may be published"))
    return violations


def check_file_sizes(files: list[Path], root: Path) -> list[Violation]:
    violations = []
    for path in files:
        size = path.stat().st_size
        if size > MAX_FILE_SIZE_BYTES:
            rel = path.relative_to(root)
            violations.append(Violation("oversized-file", str(rel), None, f"{size} bytes exceeds {MAX_FILE_SIZE_BYTES} byte limit"))
    return violations


def check_secrets(files: list[Path], root: Path) -> list[Violation]:
    violations = []
    for path in files:
        lines = read_text_lines(path)
        if lines is None:
            continue
        rel = str(path.relative_to(root))
        for lineno, line in enumerate(lines, start=1):
            for category, pattern in SECRET_PATTERNS:
                m = pattern.search(line)
                if m:
                    violations.append(Violation("secret-pattern", rel, lineno, f"{category}: {mask(m.group(0))}"))

            if KNOWN_SAFE_ENV_VARS_RE.match(line):
                continue

            bearer_m = BEARER_RE.search(line)
            if bearer_m:
                value = bearer_m.group(1).strip("\"'.,;")
                if not is_placeholder_value(value) and re.fullmatch(r"[A-Za-z0-9._\-]{20,}", value):
                    violations.append(Violation("bearer-token-value", rel, lineno, f"non-placeholder bearer value: {mask(value)}"))

            for category, pattern in ASSIGNMENT_PATTERNS:
                m = pattern.search(line)
                if m:
                    value = m.group(1).strip("\"'.,;")
                    if not is_placeholder_value(value) and len(value) >= 6:
                        violations.append(Violation("credential-assignment", rel, lineno, f"{category}: {mask(value)}"))
    return violations


def check_local_paths(files: list[Path], root: Path) -> list[Violation]:
    violations = []
    for path in files:
        lines = read_text_lines(path)
        if lines is None:
            continue
        rel = str(path.relative_to(root))
        if _is_self(rel):
            continue
        for lineno, line in enumerate(lines, start=1):
            for category, pattern in LOCAL_PATH_PATTERNS:
                if pattern.search(line):
                    violations.append(Violation("local-path", rel, lineno, f"{category} found"))
            if LOCALHOST_RE.search(line) and "example" not in line.lower():
                violations.append(Violation("local-path", rel, lineno, "localhost with an operational port"))
    return violations


def check_academic_terms(files: list[Path], root: Path) -> list[Violation]:
    violations = []
    term_patterns = [(t, re.compile(r"\b" + re.escape(t) + r"\b", re.IGNORECASE)) for t in ACADEMIC_TERMS]
    for path in files:
        lines = read_text_lines(path)
        if lines is None:
            continue
        rel = str(path.relative_to(root))
        if _is_self(rel):
            continue
        for lineno, line in enumerate(lines, start=1):
            for term, pattern in term_patterns:
                if pattern.search(line):
                    violations.append(Violation("academic-reference", rel, lineno, f"forbidden term '{term}'"))
    return violations


def check_personal_identifiers(files: list[Path], root: Path) -> list[Violation]:
    violations = []
    for path in files:
        lines = read_text_lines(path)
        if lines is None:
            continue
        rel = str(path.relative_to(root))
        if _is_self(rel):
            continue
        if rel.replace("\\", "/") in PERSONAL_IDENTIFIER_EXEMPT_FILES:
            continue
        for lineno, line in enumerate(lines, start=1):
            for category, pattern in PERSONAL_IDENTIFIER_PATTERNS:
                if pattern.search(line):
                    violations.append(Violation("personal-identifier", rel, lineno, category))
    return violations


def check_total_size(files: list[Path], root: Path) -> list[Violation]:
    total = sum(p.stat().st_size for p in files)
    if total > MAX_TOTAL_SIZE_BYTES:
        return [Violation(
            "oversized-tree", str(root), None,
            f"total tree size {total} bytes exceeds {MAX_TOTAL_SIZE_BYTES} byte budget",
        )]
    return []


def check_strict_whitelist(files: list[Path], root: Path) -> list[Violation]:
    violations = []
    for path in files:
        rel = str(path.relative_to(root)).replace("\\", "/")
        if rel in ALLOWED_TOP_LEVEL_ENTRIES:
            continue
        if any(rel.startswith(prefix) for prefix in ALLOWED_DIR_PREFIXES):
            continue
        violations.append(Violation("not-in-whitelist", rel, None, "file is not part of the approved public whitelist"))
    return violations


def check_private_repo_refs(files: list[Path], root: Path) -> list[Violation]:
    violations = []
    for path in files:
        lines = read_text_lines(path)
        if lines is None:
            continue
        rel = str(path.relative_to(root))
        if _is_self(rel):
            continue
        for lineno, line in enumerate(lines, start=1):
            if PRIVATE_REPO_RE.search(line):
                violations.append(Violation("private-repo-reference", rel, lineno, "reference to the private source repository"))
    return violations


def run_all_checks(root: Path) -> list[Violation]:
    files = list(iter_files(root))
    violations: list[Violation] = []
    violations += check_required_files(root)
    violations += check_disallowed_extensions(files, root)
    violations += check_env_files(files, root)
    violations += check_file_sizes(files, root)
    violations += check_total_size(files, root)
    violations += check_secrets(files, root)
    violations += check_local_paths(files, root)
    violations += check_academic_terms(files, root)
    violations += check_personal_identifiers(files, root)
    violations += check_private_repo_refs(files, root)
    violations += check_strict_whitelist(files, root)
    return violations


def _self_test_license_is_scanned() -> list[str]:
    """Internal control: prove that LICENSE is actually content-scanned, and
    that a forbidden term placed in it would fail the validator -- while the
    real, expected copyright line does not.

    Returns a list of failure descriptions (empty list == self-test passed).
    Runs against a throwaway temp directory; never touches the real tree.
    """
    import tempfile

    failures: list[str] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)

        clean_license = tmp_root / "LICENSE_clean"
        clean_license.write_text("Copyright (c) 2026 Karim Bettaieb\n\nAll Rights Reserved.\n", encoding="utf-8")
        clean_license = clean_license.rename(tmp_root / "LICENSE")

        if read_text_lines(clean_license) is None:
            failures.append("LICENSE is not being read as text -- the extensionless-filename fix is not working.")
        else:
            personal_violations = check_personal_identifiers([clean_license], tmp_root)
            if personal_violations:
                failures.append(
                    "The real copyright line in LICENSE incorrectly triggers "
                    "check_personal_identifiers (the exemption is not working)."
                )
            academic_violations = check_academic_terms([clean_license], tmp_root)
            if academic_violations:
                failures.append("A clean LICENSE unexpectedly triggered check_academic_terms.")

        dirty_license = tmp_root / "LICENSE"
        dirty_license.write_text(
            "Copyright (c) 2026 Karim Bettaieb\n\nThis mentions CITEF, a forbidden term.\n",
            encoding="utf-8",
        )
        dirty_violations = check_academic_terms([dirty_license], tmp_root)
        if not dirty_violations:
            failures.append(
                "A forbidden term ('CITEF') placed in LICENSE did NOT cause a "
                "violation -- LICENSE is effectively not being scanned."
            )

    return failures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate a public showcase tree against publication safety rules."
    )
    parser.add_argument("path", help="Root directory to validate (e.g. '.' or 'public-demo').")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.path).resolve()

    if not root.is_dir():
        print(f"ERROR: '{root}' is not a directory.")
        sys.exit(1)

    self_test_failures = _self_test_license_is_scanned()
    if self_test_failures:
        print("INTERNAL SELF-TEST FAILED -- the validator itself is not trustworthy:\n")
        for f in self_test_failures:
            print(f"  - {f}")
        sys.exit(1)
    print("Internal self-check: LICENSE content is scanned, and a forbidden term in it fails validation -- PASS")
    print()

    violations = run_all_checks(root)

    print(f"Validated tree: {root}")
    print(f"Files scanned: {sum(1 for _ in iter_files(root))}")
    print()

    if not violations:
        print("PASS -- no violations found.")
        sys.exit(0)

    print(f"FAIL -- {len(violations)} violation(s) found:\n")
    for v in violations:
        print(f"  {v}")

    sys.exit(1)


if __name__ == "__main__":
    main()
