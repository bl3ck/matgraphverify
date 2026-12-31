"""Validate PR title Conventional Commits style, ## Summary content, and release hints."""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ALLOWED_TYPES = (
    "feat",
    "fix",
    "perf",
    "refactor",
    "test",
    "docs",
    "build",
    "ci",
    "chore",
    "style",
    "revert",
)

CONVENTIONAL_TITLE_RE = re.compile(
    r"^(?P<type>"
    + "|".join(ALLOWED_TYPES)
    + r")(?:\((?P<scope>[a-z0-9][a-z0-9._/-]*)\))?(?P<breaking>!)?: (?P<description>.+)$"
)

HTML_COMMENT_RE = re.compile(r"<!--[\s\S]*?-->")
MIN_SUMMARY_WORDS = 3
MIN_SUMMARY_CHARS = 15
PLACEHOLDER_SUMMARIES = frozenset({"tbd", "todo", "wip", "none", "n/a", "na", "..."})
BOT_LOGINS = frozenset({"dependabot[bot]", "renovate[bot]", "github-actions[bot]"})
AI_TRAILER_RE = re.compile(
    r"^co-authored-by:.*\b(claude|copilot|codex|gemini|anthropic|openai|cursor)\b",
    re.IGNORECASE | re.MULTILINE,
)


@dataclass
class PrCheckResult:
    """Structured outcome of PR metadata checks."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notices: list[str] = field(default_factory=list)
    commit_type: str | None = None
    scope: str | None = None
    breaking: bool = False
    semver_preview: str = "unknown"

    @property
    def ok(self) -> bool:
        return not self.errors


def strip_html_comments(text: str) -> str:
    """Remove HTML comments (such as template placeholder guidance) from Markdown."""
    return HTML_COMMENT_RE.sub("", text)


def extract_section(body: str, heading: str) -> str | None:
    """Extract cleaned Markdown content under ``## <heading>`` up to the next heading."""
    cleaned = strip_html_comments(body)
    pattern = re.compile(
        rf"^#{{1,6}}\s+{re.escape(heading)}\b[^\n]*$",
        re.IGNORECASE | re.MULTILINE,
    )
    match = pattern.search(cleaned)
    if match is None:
        return None
    rest = cleaned[match.end() :]
    next_heading = re.search(r"^#{1,6}\s+", rest, re.MULTILINE)
    section = rest[: next_heading.start()] if next_heading else rest
    return section.strip()


def validate_title(title: str) -> tuple[list[str], list[str], dict[str, Any]]:
    """Validate Conventional Commits v1.0.0 formatting on a PR title."""
    errors: list[str] = []
    warnings: list[str] = []
    meta: dict[str, Any] = {"type": None, "scope": None, "breaking": False}

    stripped = title.strip()
    if title != stripped:
        errors.append("PR title must not have leading or trailing whitespace.")
    if not stripped:
        errors.append("PR title cannot be empty.")
        return errors, warnings, meta

    match = CONVENTIONAL_TITLE_RE.match(stripped)
    if match is None:
        allowed = ", ".join(ALLOWED_TYPES)
        errors.append(
            "PR title must follow Conventional Commits (`<type>[optional (scope)][!]: "
            "<description>`), e.g. `fix(units): preserve meV prefix scaling`. "
            f"Allowed lowercase types: {allowed}."
        )
        return errors, warnings, meta

    desc = match.group("description").strip()
    if len(desc) < 5 or not re.search(r"[A-Za-z0-9]{2,}", desc):
        errors.append("PR title description after ':' must be at least 5 meaningful characters.")
    if desc.endswith("."):
        warnings.append("PR title description ends with a period; consider omitting trailing '.'")
    if len(stripped) > 72:
        warnings.append(
            f"PR title is {len(stripped)} characters (>72); consider keeping subject <=72 chars."
        )

    meta["type"] = match.group("type")
    meta["scope"] = match.group("scope")
    meta["breaking"] = bool(match.group("breaking"))
    return errors, warnings, meta


def validate_summary(body: str, *, author_login: str = "") -> tuple[list[str], list[str]]:
    """Require a substantive ``## Summary`` section in human-authored PR descriptions."""
    errors: list[str] = []
    warnings: list[str] = []

    if author_login in BOT_LOGINS:
        cleaned_bot = strip_html_comments(body).strip()
        if len(cleaned_bot) < MIN_SUMMARY_CHARS:
            errors.append("Bot PR description cannot be empty.")
        return errors, warnings

    summary = extract_section(body, "Summary")
    if summary is None:
        errors.append(
            "PR description must include a `## Summary` heading describing what changed and why "
            "(matching `.github/pull_request_template.md`)."
        )
        return errors, warnings

    plain_lines = [re.sub(r"^\s*(?:[-*+>]|\d+\.)\s*", "", line) for line in summary.splitlines()]
    plain = " ".join(plain_lines).strip()
    compact = "".join(plain.split())
    words = re.findall(r"[A-Za-z0-9]{2,}", plain)

    if (
        plain.lower() in PLACEHOLDER_SUMMARIES
        or len(compact) < MIN_SUMMARY_CHARS
        or len(words) < MIN_SUMMARY_WORDS
    ):
        errors.append(
            "PR `## Summary` section is empty or too brief. Replace the HTML placeholder comment "
            "with a clear explanation (at least 3 words / 15 non-space characters)."
        )
    return errors, warnings


def evaluate_pr(
    *,
    title: str,
    body: str,
    author_login: str = "",
    commits: list[dict[str, str]] | None = None,
) -> PrCheckResult:
    """Evaluate all PR title, summary, commit hygiene, and SemVer impact rules."""
    result = PrCheckResult()

    title_errs, title_warns, meta = validate_title(title)
    result.errors.extend(title_errs)
    result.warnings.extend(title_warns)
    result.commit_type = meta["type"]
    result.scope = meta["scope"]

    summary_errs, summary_warns = validate_summary(body, author_login=author_login)
    result.errors.extend(summary_errs)
    result.warnings.extend(summary_warns)

    cleaned_body = strip_html_comments(body)
    body_breaking = "BREAKING CHANGE:" in cleaned_body or "BREAKING-CHANGE:" in cleaned_body

    non_conventional_commits: list[str] = []
    commit_breaking = False
    commit_feat = False
    has_ai_trailer = False

    for commit in commits or []:
        msg = commit.get("message", "")
        sha = commit.get("sha", "")[:7]
        lines = msg.splitlines()
        subject = lines[0].strip() if lines else ""
        if subject.startswith("Merge "):
            continue
        cmatch = CONVENTIONAL_TITLE_RE.match(subject)
        if cmatch is None:
            non_conventional_commits.append(f"{sha or 'unknown'}: {subject!r}")
        else:
            if cmatch.group("breaking"):
                commit_breaking = True
            if cmatch.group("type") == "feat":
                commit_feat = True
        if "BREAKING CHANGE:" in msg or "BREAKING-CHANGE:" in msg:
            commit_breaking = True
        if AI_TRAILER_RE.search(msg):
            has_ai_trailer = True

    result.breaking = bool(meta["breaking"] or body_breaking or commit_breaking)

    if result.breaking:
        result.semver_preview = "major (`!:` or `BREAKING CHANGE:` present)"
    elif meta["type"] == "feat" or commit_feat:
        result.semver_preview = "minor (`feat`)"
    elif meta["type"] is not None:
        result.semver_preview = f"patch (`{meta['type']}`)"

    if non_conventional_commits:
        sample = "; ".join(non_conventional_commits[:3])
        result.warnings.append(
            "Some individual commits do not follow Conventional Commits "
            f"({sample}). Use 'Squash and merge' if landing without amending commits."
        )

    ai_section = extract_section(body, "AI Assistance Disclosure")
    if has_ai_trailer and (ai_section is not None and len(ai_section.strip()) < 10):
        result.warnings.append(
            "Commits include AI Co-Authored-By trailers, but `## AI Assistance Disclosure` "
            "is still empty (see `CONTRIBUTING.md`)."
        )

    if result.breaking:
        result.notices.append(
            "Breaking change detected: `scripts/release_version.py` will compute a MAJOR RC "
            "bump (e.g. `v1.0.0-rc.1`) on merge unless manually dispatched with a `minor`/`patch` "
            "bump override."
        )

    return result


def fetch_pr_commits(repo: str, pr_number: int, token: str) -> list[dict[str, str]]:
    """Fetch PR commit messages from the GitHub REST API cleanly (best-effort)."""
    if not repo or not pr_number or not token:
        return []
    url = f"https://api.github.com/repos/{repo}/pulls/{pr_number}/commits?per_page=100"
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "matgraphverify-pr-hygiene",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError):
        return []

    commits: list[dict[str, str]] = []
    for item in payload:
        commit_obj = item.get("commit") or {}
        commits.append(
            {
                "sha": str(item.get("sha", "")),
                "message": str(commit_obj.get("message", "")),
            }
        )
    return commits


def _format_step_summary(title: str, result: PrCheckResult) -> str:
    status = "PASSED" if result.ok else "FAILED"
    lines = [
        f"## PR Hygiene Check: {status}",
        "",
        f"- **Title:** `{title}`",
        f"- **SemVer RC preview:** {result.semver_preview}",
    ]
    if result.errors:
        lines.extend(["", "### Errors"])
        lines.extend(f"- {err}" for err in result.errors)
    if result.warnings:
        lines.extend(["", "### Warnings"])
        lines.extend(f"- {warn}" for warn in result.warnings)
    if result.notices:
        lines.extend(["", "### Notes"])
        lines.extend(f"- {note}" for note in result.notices)
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check PR title and summary conventions.")
    parser.add_argument("--event-path", type=Path, default=None)
    parser.add_argument("--title", default=None)
    parser.add_argument("--body", default=None)
    parser.add_argument("--author", default="")
    args = parser.parse_args(argv)

    title = args.title or ""
    body = args.body or ""
    author = args.author
    commits: list[dict[str, str]] = []

    if args.event_path is not None:
        event = json.loads(args.event_path.read_text(encoding="utf-8"))
        pr = event.get("pull_request") or {}
        title = pr.get("title") or ""
        body = pr.get("body") or ""
        author = str((pr.get("user") or {}).get("login") or "")
        repo = os.environ.get("GITHUB_REPOSITORY", "")
        pr_num = int(pr.get("number") or 0)
        token = os.environ.get("GH_TOKEN", "") or os.environ.get("GITHUB_TOKEN", "")
        commits = fetch_pr_commits(repo, pr_num, token)

    result = evaluate_pr(title=title, body=body, author_login=author, commits=commits)

    for err in result.errors:
        print(f"::error::{err}")
    for warn in result.warnings:
        print(f"::warning::{warn}")
    for note in result.notices:
        print(f"::notice::{note}")

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    summary_md = _format_step_summary(title, result)
    if summary_path:
        with Path(summary_path).open("a", encoding="utf-8") as fh:
            fh.write(summary_md)
    else:
        print(summary_md)

    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
