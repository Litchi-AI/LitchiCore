"""Search the solver notes without importing a simulator or maintaining a registry."""

from __future__ import annotations

import argparse
import json
import posixpath
import re
from pathlib import Path
from typing import TextIO

from litchisim.core.demo_registry import repository_root

_CUSTOM = Path("src/litchisim/engine/backend/custom")


def _custom() -> Path:
    # The wheel includes the notes but not demo implementations. Prefer an
    # editable checkout when available, just as the demo CLI does.
    try:
        return repository_root() / _CUSTOM
    except ValueError:
        package = Path(__file__).resolve().parents[1]
        return package / _CUSTOM.relative_to("src/litchisim")


def _words(text: str) -> set[str]:
    text = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)
    return set(re.findall(r"[^\W_]+", text.casefold()))


def _path(path: Path) -> str:
    cwd = Path.cwd()
    return (path.relative_to(cwd) if path.is_relative_to(cwd) else path).as_posix()


def _record(note: Path, text: str) -> dict:
    # The note owns the identity. One implementation can span several files,
    # including ones under demos that may be absent in a sparse checkout.
    links = re.findall(r"\]\(((?!/)[^)\s:#]+\.(?:py|cu|cuh|cpp|h))(?:#[^)]*)?\)", text)
    sources = []
    for link in dict.fromkeys(links):
        file = (note.parent / link).resolve()
        present = file.is_file()
        # An absent demo still has a useful repository path in a wheel.
        path = (
            _path(file)
            if present
            else posixpath.normpath(
                f"{_CUSTOM.as_posix()}/docs/{note.parent.name}/{link}"
            )
        )
        sources.append({"path": path, "present": present})
    title, _, body = text.partition("\n")
    body = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", " ".join(body.split()))
    return {
        "id": note.parent.name,
        "title": title.removeprefix("# ").strip(),
        "summary": re.split(r"(?<=\.)\s+", body, maxsplit=1)[0],
        "readme": _path(note),
        "sources": sources,
    }


def _lookup(custom: Path, terms: list[str], solver_id: str | None) -> list[dict]:
    notes = sorted((custom / "docs").glob("*/README.md"))
    if not notes:
        raise ValueError(f"no solver documentation found in {custom / 'docs'}")
    query = _words(" ".join(terms))
    if terms and not query:
        raise ValueError("use words describing a physical input or response")
    rows = []
    for note in notes:
        if solver_id is not None and note.parent.name != solver_id:
            continue
        text = note.read_text(encoding="utf-8")
        matched = query & _words(f"{note.parent.name} {text}") if query else set()
        if query and not matched:
            continue
        row = _record(note, text)
        if query:
            row["matched"] = sorted(matched)
        if solver_id is not None:
            row["text"] = text
        rows.append(row)

    if solver_id is not None and not rows:
        raise ValueError(f"unknown solver {solver_id!r}. Try 'litchisim solver list'.")
    if query:
        exact = " ".join(terms).casefold()
        rows.sort(
            key=lambda r: (
                r["id"].casefold() != exact,
                -len(r["matched"]),
                -len(query & _words(r["id"])),
            )
        )
    return rows


def _command(args: argparse.Namespace, stdout: TextIO, stderr: TextIO) -> int:
    del stderr
    custom = _custom()
    rows = _lookup(custom, args.terms, args.solver_id)
    if args.output is not None:
        from .solver_export import export_reference

        reference = export_reference(custom, rows, args.output)
        stdout.write(
            (json.dumps(reference, indent=2) if args.json else reference["instruction"])
            + "\n"
        )
        return 0

    if args.json:
        json.dump(rows[0] if args.solver_id is not None else rows, stdout, indent=2)
        stdout.write("\n")
    elif not rows:
        stdout.write(
            "No matching notes. Try other physical terms or 'litchisim solver list'.\n"
        )
    else:
        for row in rows:
            score = f"  [matched: {', '.join(row['matched'])}]" if args.terms else ""
            stdout.write(f"{row['id']}  {row['title']}{score}\n")
            if args.terms:
                stdout.write(f"  {row['summary']}\n")
            if args.terms or args.solver_id is not None:
                stdout.write(f"  {row['readme']}\n")
                for src in row["sources"]:
                    status = (
                        ""
                        if src["present"]
                        else " (repository path, unavailable locally)"
                    )
                    stdout.write(f"  {src['path']}{status}\n")
            if "text" in row:
                stdout.write("\n" + row["text"].rstrip() + "\n")
    return 0


def register(commands: argparse._SubParsersAction) -> None:
    parser = commands.add_parser("solver", help="Find documented physical mechanisms.")
    parser.set_defaults(_handler=_command, terms=[], solver_id=None, output=None)
    actions = parser.add_subparsers(required=True)
    listing = actions.add_parser("list", help="List documented solver IDs and titles.")
    search = actions.add_parser(
        "search",
        help="Rank notes by matching physical terms.",
        description="Search by English physical terms such as yield stress, by solver ID or by symbol.",
    )
    search.add_argument(
        "terms",
        nargs="+",
        metavar="term",
        help="Material, load, boundary condition or response.",
    )
    show = actions.add_parser(
        "show", help="Read one solver note and locate its source."
    )
    show.add_argument("solver_id")
    export = actions.add_parser(
        "export", help="Prepare a file-only reference for an agent."
    )
    export.add_argument(
        "output", type=Path, help="New directory for library/ and agent.txt."
    )
    for action in (listing, search, show, export):
        action.add_argument(
            "--json", action="store_true", help="Print machine-readable results."
        )
