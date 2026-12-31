"""Compute RC tags, current Docker versions, and RC-to-final promotion metadata from Git history."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

STABLE_TAG_RE = re.compile(r"^v(?P<major>\d+)\.(?P<minor>\d+)\.(?P<patch>\d+)$")
RC_TAG_RE = re.compile(r"^v(?P<major>\d+)\.(?P<minor>\d+)\.(?P<patch>\d+)-rc\.(?P<rc>\d+)$")
BREAKING_SUBJECT_RE = re.compile(r"^[a-zA-Z0-9_-]+(?:\([^)]+\))?!:")
FEAT_SUBJECT_RE = re.compile(r"^feat(?:\([^)]+\))?:")


def _git(repo_root: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def _parse_tags(
    tags: list[str],
) -> tuple[list[tuple[tuple[int, int, int], str]], list[tuple[tuple[int, int, int, int], str]]]:
    stable: list[tuple[tuple[int, int, int], str]] = []
    rcs: list[tuple[tuple[int, int, int, int], str]] = []
    for tag in tags:
        if m := STABLE_TAG_RE.match(tag):
            ver = (int(m.group("major")), int(m.group("minor")), int(m.group("patch")))
            stable.append((ver, tag))
        elif m := RC_TAG_RE.match(tag):
            ver = (
                int(m.group("major")),
                int(m.group("minor")),
                int(m.group("patch")),
                int(m.group("rc")),
            )
            rcs.append((ver, tag))
    stable.sort(key=lambda item: item[0])
    rcs.sort(key=lambda item: item[0])
    return stable, rcs


def _infer_bump(repo_root: Path, base_tag: str | None, override: str) -> str:
    if override in {"patch", "minor", "major"}:
        return override
    rev_range = f"{base_tag}..HEAD" if base_tag else "HEAD"
    raw = _git(repo_root, "log", rev_range, "--format=%s%n%b%x00")
    bump = "patch"
    for entry in raw.split("\x00"):
        entry = entry.strip()
        if not entry:
            continue
        lines = entry.splitlines()
        subject = lines[0].strip()
        body = "\n".join(lines[1:])
        if (
            BREAKING_SUBJECT_RE.match(subject)
            or "BREAKING CHANGE:" in body
            or "BREAKING-CHANGE:" in body
        ):
            return "major"
        if FEAT_SUBJECT_RE.match(subject):
            bump = "minor"
    return bump


def compute_next_rc(repo_root: Path, bump_override: str = "auto") -> dict[str, str]:
    """Determine the next RC version for HEAD if HEAD is ahead of existing release tags."""
    head_tags = [
        line.strip() for line in _git(repo_root, "tag", "--points-at", "HEAD").splitlines()
    ]
    tagged_release_refs = [t for t in head_tags if STABLE_TAG_RE.match(t) or RC_TAG_RE.match(t)]
    if tagged_release_refs:
        return {
            "should_release": "false",
            "reason": f"HEAD already tagged with {', '.join(tagged_release_refs)}",
        }

    all_tags = [
        line.strip() for line in _git(repo_root, "tag", "-l", "v*").splitlines() if line.strip()
    ]
    stable_tags, rc_tags = _parse_tags(all_tags)

    base_tuple = stable_tags[-1][0] if stable_tags else (0, 0, 0)
    base_tag = stable_tags[-1][1] if stable_tags else ""

    rev_range = f"{base_tag}..HEAD" if base_tag else "HEAD"
    commit_count = int(_git(repo_root, "rev-list", "--count", rev_range).strip())
    if commit_count == 0:
        return {
            "should_release": "false",
            "reason": f"No commits ahead of stable tag {base_tag or '<root>'}",
        }

    bump = _infer_bump(repo_root, base_tag or None, bump_override)
    if bump == "major":
        target = (base_tuple[0] + 1, 0, 0)
    elif bump == "minor":
        target = (base_tuple[0], base_tuple[1] + 1, 0)
    else:
        target = (base_tuple[0], base_tuple[1], base_tuple[2] + 1)

    # Never decrease the target version if an unpromoted higher RC already exists.
    higher_rc_bases = [ver[:3] for ver, _ in rc_tags if ver[:3] > base_tuple]
    if higher_rc_bases:
        highest_rc_base = max(higher_rc_bases)
        if highest_rc_base > target:
            target = highest_rc_base

    matching_rc_nums = [ver[3] for ver, _ in rc_tags if ver[:3] == target]
    next_rc = (max(matching_rc_nums) + 1) if matching_rc_nums else 1

    ver_str = f"{target[0]}.{target[1]}.{target[2]}"
    return {
        "should_release": "true",
        "bump": bump,
        "previous_stable_tag": base_tag,
        "target_final_tag": f"v{ver_str}",
        "rc_tag": f"v{ver_str}-rc.{next_rc}",
        "pep440_version": f"{ver_str}rc{next_rc}",
    }


def resolve_current_version(repo_root: Path, ref: str = "HEAD") -> dict[str, str]:
    """Resolve a PEP 440 version string for ref suitable for Docker/CI package metadata."""
    head_tags = [
        line.strip() for line in _git(repo_root, "tag", "--points-at", ref).splitlines() if line
    ]
    stable_head, rc_head = _parse_tags(head_tags)
    if stable_head:
        ver_tuple, tag = stable_head[-1]
        return {"pep440_version": f"{ver_tuple[0]}.{ver_tuple[1]}.{ver_tuple[2]}", "tag": tag}
    if rc_head:
        ver_tuple, tag = rc_head[-1]
        return {
            "pep440_version": f"{ver_tuple[0]}.{ver_tuple[1]}.{ver_tuple[2]}rc{ver_tuple[3]}",
            "tag": tag,
        }

    next_rc = compute_next_rc(repo_root)
    target = next_rc.get("target_final_tag", "v0.3.0").removeprefix("v")
    prev_tag = next_rc.get("previous_stable_tag", "")
    rev_range = f"{prev_tag}..{ref}" if prev_tag else ref
    ahead = int(_git(repo_root, "rev-list", "--count", rev_range).strip())
    return {"pep440_version": f"{target}.dev{ahead}", "tag": ""}


def resolve_promote(repo_root: Path, requested_rc: str = "", ref: str = "HEAD") -> dict[str, str]:
    """Resolve the RC tag, exact commit, final tag, and previous stable tag for promotion."""
    all_tags = [
        line.strip() for line in _git(repo_root, "tag", "-l", "v*").splitlines() if line.strip()
    ]
    stable_tags, rc_tags = _parse_tags(all_tags)
    latest_stable = stable_tags[-1][0] if stable_tags else (0, 0, 0)

    requested = requested_rc.strip()
    if requested:
        match = RC_TAG_RE.match(requested)
        if not match:
            raise ValueError(
                f"Invalid RC tag {requested!r}; expected format vX.Y.Z-rc.N (e.g. v0.3.0-rc.1)."
            )
        rc_tag = requested
        existing_rcs = {tag: ver for ver, tag in rc_tags}
        if rc_tag not in existing_rcs:
            raise ValueError(f"RC tag {rc_tag!r} does not exist in repository.")
        rc_tuple = existing_rcs[rc_tag]
    else:
        merged_raw = _git(repo_root, "tag", "-l", "v*-rc.*", "--merged", ref)
        merged_set = {line.strip() for line in merged_raw.splitlines() if line.strip()}
        candidates = [
            (ver, tag) for ver, tag in rc_tags if tag in merged_set and ver[:3] > latest_stable
        ]
        if not candidates:
            stable_label = stable_tags[-1][1] if stable_tags else "<none>"
            raise ValueError(
                f"No unpromoted RC tag found on {ref} ahead of latest stable tag {stable_label}."
            )
        rc_tuple, rc_tag = max(candidates, key=lambda item: item[0])

    ver_tuple = rc_tuple[:3]
    ver_str = f"{ver_tuple[0]}.{ver_tuple[1]}.{ver_tuple[2]}"
    final_tag = f"v{ver_str}"

    existing_stables = {tag for _, tag in stable_tags}
    if final_tag in existing_stables:
        raise ValueError(f"Final tag {final_tag!r} already exists in repository.")

    rc_commit = _git(repo_root, "rev-parse", f"{rc_tag}^{{commit}}").strip()
    prior_stables = [(ver, tag) for ver, tag in stable_tags if ver < ver_tuple]
    previous_stable_tag = prior_stables[-1][1] if prior_stables else ""

    return {
        "rc_tag": rc_tag,
        "rc_commit": rc_commit,
        "final_tag": final_tag,
        "pep440_version": ver_str,
        "previous_stable_tag": previous_stable_tag,
    }


def _emit(payload: dict[str, str], output_format: str) -> None:
    for key, value in payload.items():
        if output_format == "github" and "\n" in value:
            raise ValueError(f"Multiline output not supported for {key}")
        print(f"{key}={value}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MatGraphVerify CI release version helper")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_rc = sub.add_parser("next-rc", help="Compute next RC tag from commits ahead of stable")
    p_rc.add_argument("--bump", choices=["auto", "patch", "minor", "major"], default="auto")
    p_rc.add_argument("--format", choices=["env", "github"], default="env")

    p_promote = sub.add_parser("resolve-promote", help="Resolve final promotion metadata from RC")
    p_promote.add_argument("--rc-tag", default="")
    p_promote.add_argument("--ref", default="HEAD")
    p_promote.add_argument("--format", choices=["env", "github"], default="env")

    p_cur = sub.add_parser("current-version", help="Resolve PEP 440 version for HEAD/ref")
    p_cur.add_argument("--ref", default="HEAD")
    p_cur.add_argument("--format", choices=["env", "github"], default="env")

    args = parser.parse_args(argv)
    try:
        if args.cmd == "next-rc":
            result = compute_next_rc(args.repo_root, bump_override=args.bump)
        elif args.cmd == "resolve-promote":
            result = resolve_promote(args.repo_root, requested_rc=args.rc_tag, ref=args.ref)
        else:
            result = resolve_current_version(args.repo_root, ref=args.ref)
    except (ValueError, subprocess.CalledProcessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    _emit(result, args.format)
    if args.format == "github" and os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as fh:
            for key, value in result.items():
                fh.write(f"{key}={value}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
