#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check report.md and write findings.json from it.

The report is the single source: its status line, answer, Findings (one
'### F1. <title>' subsection each, with Priority, Confidence, Problem, Fix and
Validation), Measurements, Setup, "Not established" and "Next steps" sections become
findings.json, so the two always agree. A findings table with Fix and Validation
columns is also accepted. Errors are only problems that stop the JSON from being
built or make it wrong: missing sections, parts or columns, unknown or duplicate
IDs, bad status or priority values, unsupported links and missing local link
targets. There are no style warnings, and it does not judge whether the diagnosis
is correct. When the report's directory holds inputs.json from triage, it also
confirms that those inputs are unchanged. Prints a short JSON result and exits 1
on errors without writing findings.json. With --emit it prints findings.json to
stdout for a shell redirect and the short result to stderr.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys

MAX_BYTES = 256 * 1024
STATUSES = ("complete", "inconclusive", "blocked")
LEVELS = ("high", "medium", "low")
LINK = re.compile(r"(?<!!)\[([^\]]*)\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
SCHEME = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*):")
HTTPS = re.compile(r"https://([^/?#@\s]+)(?:[/?#][^\s]*)?")
BARE_URL = re.compile(r"https://[^\s<>()\[\]`|\"']+")
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
FENCE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
STATUS = re.compile(r"\*\*Status:?\*\*:?\s*`?([A-Za-z]+)", re.IGNORECASE)
NUMBER = re.compile(r"^\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*([^\d\s][^\d]*)?$")
QUALIFIER = re.compile(
    r"^\s*(?:(?:about|approximately|approx|around|roughly|nearly|almost|up to|at least|"
    r"at most|over|under)\b\.?|~|≈|<=|>=|≤|≥|<|>)\s*",
    re.IGNORECASE,
)
NOTE = re.compile(r"\s*[;(]")
MEASUREMENT_COLUMNS = {
    "id": ("id",),
    "name": ("measurement", "metric", "name", "quantity"),
    "value": ("value",),
    "unit": ("unit",),
    "scope": ("scope",),
    "source": ("source",),
}
FINDING_COLUMNS = {
    "id": ("id",),
    "priority": ("priority",),
    "confidence": ("confidence",),
    "title": ("finding", "title"),
    "fix": ("fix", "proposed fix", "action"),
    "validation": ("validation", "validate", "how to validate"),
}
FINDING_HEADING = re.compile(
    r"^###\s+\**(F[1-9][0-9]*)\**\s*[.:)\-–—]?\s*(.*?)\s*#*\s*$"
)
PART_NAMES = {
    "priority": "priority",
    "confidence": "confidence",
    "problem": "problem",
    "issue": "problem",
    "cause": "problem",
    "fix": "fix",
    "proposed fix": "fix",
    "validation": "validation",
    "validate": "validation",
    "how to validate": "validation",
    "docs": "docs",
    "documentation": "docs",
}
# A part label is bold with a period or colon ("**Fix.**", "**Docs:**", "**Fix**:") or starts a line ("Fix:").
# Bold words without punctuation and words that end a sentence before the next label are text.
PART = re.compile(
    r"(?:^|(?<=[\s·|,;]))(?:\*\*|__)(Priority|Confidence|Problem|Issue|Cause|Fix|Proposed fix|"
    r"Validation|Validate|How to validate|Docs|Documentation)[ \t]*"
    r"(?:[.:][ \t]*(?:\*\*|__)|(?:\*\*|__)[ \t]*[.:])[ \t]*|"
    r"^(Priority|Confidence|Problem|Fix|Validation|Docs)[ \t]*:[ \t]*",
    re.IGNORECASE | re.MULTILINE,
)


def https_url(url):
    """True for an https URL with a host and no credentials, whitespace or control characters."""
    if not isinstance(url, str) or any(ch.isspace() or ord(ch) < 32 for ch in url):
        return False
    match = HTTPS.fullmatch(url)
    return bool(match) and bool(match.group(1).split(":")[0])


def documentation_links(text):
    """Markdown links, then bare https URLs outside them; one entry per URL, in order."""
    links, seen = [], set()
    candidates = [
        (label.strip(), url)
        for label, url in LINK.findall(text)
        if url.lower().startswith("https://")
    ]
    candidates += [
        ("", url.rstrip(".,;:!?*_")) for url in BARE_URL.findall(LINK.sub(" ", text))
    ]
    for label, url in candidates:
        if url not in seen and https_url(url):
            seen.add(url)
            links.append({"title": label or url, "url": url})
    return links


def percent_decode(text):
    return re.sub(
        r"(?:%[0-9A-Fa-f]{2})+",
        lambda m: bytes.fromhex(m.group(0).replace("%", "")).decode("utf-8", "replace"),
        text,
    )


def split_row(line):
    cells, current, code = [], "", False
    body = line.strip()
    body = body[1:] if body.startswith("|") else body
    body = body[:-1] if body.endswith("|") and not body.endswith("\\|") else body
    index = 0
    while index < len(body):
        char = body[index]
        if char == "\\" and index + 1 < len(body) and body[index + 1] == "|":
            current += "|"
            index += 2
            continue
        if char == "`":
            code = not code
        if char == "|" and not code:
            cells.append(current.strip())
            current = ""
        else:
            current += char
        index += 1
    cells.append(current.strip())
    return cells


def fence_flags(lines, unclosed=None):
    """True for each line that is a code fence or inside a fenced code block, whose '#' lines are not headings.
    With a list as unclosed, appends the opening fence of a block that is still open at the end."""
    flags, marker = [], None
    for line in lines:
        match = FENCE.match(line)
        if marker is None:
            if match:
                marker = match.group(1)
            flags.append(marker is not None)
        else:
            flags.append(True)
            if (
                match
                and match.group(1)[0] == marker[0]
                and len(match.group(1)) >= len(marker)
                and not match.group(2).strip()
            ):
                marker = None
    if marker is not None and unclosed is not None:
        unclosed.append(marker)
    return flags


def tables(lines):
    """Yield (header, rows) for each Markdown table in lines, outside fenced code blocks."""
    fenced = fence_flags(lines)
    index = 0
    while index < len(lines):
        if (
            not fenced[index]
            and lines[index].lstrip().startswith("|")
            and index + 1 < len(lines)
            and re.fullmatch(
                r"\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*", lines[index + 1]
            )
        ):
            header = [cell.lower() for cell in split_row(lines[index])]
            rows, index = [], index + 2
            while (
                index < len(lines)
                and not fenced[index]
                and lines[index].lstrip().startswith("|")
            ):
                rows.append(split_row(lines[index]))
                index += 1
            yield header, rows
        else:
            index += 1


def columns(header, wanted):
    found = {}
    for key, names in wanted.items():
        for position, cell in enumerate(header):
            label = re.sub(r"[*_`]", "", cell).strip()
            if label in names or any(
                label.startswith(name + " ") or label.startswith(name + "(")
                for name in names
            ):
                found[key] = position
                break
    return found


def sections(lines):
    """Map lowercased level-2 headings to their lines; text before the first one is the preamble."""
    result, name, preamble = {}, None, []
    for line, fenced in zip(lines, fence_flags(lines)):
        match = None if fenced else HEADING.match(line)
        if match and len(match.group(1)) == 2:
            name = match.group(2).strip().lower()
            result[name] = []
        elif name is None:
            preamble.append(line)
        else:
            result[name].append(line)
    return preamble, result


def section(found, *keywords):
    for name, body in found.items():
        if any(keyword in name for keyword in keywords):
            return body
    return None


def paragraphs(lines):
    blocks, current = [], []
    for line, fenced in zip(lines, fence_flags(lines)):
        stripped = line.strip()
        if not stripped or (
            not fenced and (stripped.startswith("|") or HEADING.match(stripped))
        ):
            if current:
                blocks.append(" ".join(current))
                current = []
        else:
            current.append(stripped)
    if current:
        blocks.append(" ".join(current))
    return blocks


def measurement_value(text):
    """Parse "about 2.1 ms (20 steps)" as (2.1, "ms"); ranges such as "570–583 ms" stay unparsed."""
    match = NUMBER.match(NOTE.split(QUALIFIER.sub("", text, count=1), maxsplit=1)[0])
    if not match:
        return None, None
    unit = (match.group(2) or "").strip() or None
    return float(match.group(1).replace(",", "")), unit


def parse(text, errors):
    lines = text.splitlines()
    unclosed = []
    fence_flags(lines, unclosed)
    if unclosed:
        errors.append(
            "A code block opened with %s is never closed, so everything after it is code"
            % unclosed[0]
        )
    preamble, found = sections(lines)
    headings = (
        HEADING.match(line)
        for line, fenced in zip(preamble, fence_flags(preamble))
        if not fenced
    )
    title = next((m.group(2) for m in headings if m and len(m.group(1)) == 1), None)
    if not title:
        errors.append("Start the report with a '# <workload>: <answer>' title")
    status_match = STATUS.search(text)
    status = status_match.group(1).lower() if status_match else None
    if status not in STATUSES:
        errors.append(
            "Add a status line: **Status:** complete, inconclusive or blocked"
        )
    summary = " ".join(
        block
        for block in paragraphs(preamble)
        if not HEADING.match(block) and not STATUS.search(block)
    ).strip()
    if not summary:
        errors.append("Write a two- to four-sentence answer under the status line")

    setup = {}
    body = section(found, "setup")
    if body is not None:
        for header, rows in tables(body):
            for row in rows:
                if len(row) >= 2 and row[0]:
                    setup[re.sub(r"[*_`]", "", row[0]).strip()] = row[1]
            break

    measurements, measurement_ids = [], []
    body = section(found, "measurement")
    if body is None:
        if status != "blocked":
            errors.append(
                "Add a '## Measurements' section with an ID | Measurement | Value | Scope | Source table"
            )
    else:
        table = next(iter(tables(body)), None)
        position = columns(table[0], MEASUREMENT_COLUMNS) if table else {}
        missing = [
            name
            for name in ("id", "name", "value", "scope", "source")
            if name not in position
        ]
        if table is None or missing:
            errors.append(
                "The Measurements table needs columns ID, Measurement, Value, Scope and Source"
            )
        else:
            for row in table[1]:

                def cell(key):
                    return (
                        row[position[key]]
                        if key in position and position[key] < len(row)
                        else ""
                    )

                identifier = cell("id").strip("*` ")
                if not re.fullmatch(r"M[1-9][0-9]*", identifier):
                    errors.append(
                        "Measurement ID %r must look like M1, M2, ..." % identifier
                    )
                    continue
                number, unit = measurement_value(cell("value"))
                record = {
                    "id": identifier,
                    "name": cell("name"),
                    "value": cell("value"),
                    "number": number,
                    "unit": cell("unit") or unit,
                    "scope": cell("scope"),
                    "source": cell("source"),
                }
                for key in ("name", "value", "scope", "source"):
                    if not record[key]:
                        errors.append("%s needs a %s" % (identifier, key))
                measurements.append(record)
                measurement_ids.append(identifier)

    findings, finding_ids = [], []
    body = section(found, "finding")
    subsections = finding_subsections(body) if body is not None else []
    if body is None:
        if status != "blocked":
            errors.append(
                "Add a '## Findings' section with one '### F1. <title>' subsection per finding"
            )
    elif subsections:
        for identifier, heading, block in subsections:
            parts = finding_parts(block)
            priority = first_word(parts.get("priority"))
            confidence = first_word(parts.get("confidence")) or None
            if priority not in LEVELS:
                errors.append(
                    "%s needs '**Priority:** high', 'medium' or 'low' under its heading"
                    % identifier
                )
            if confidence is not None and confidence not in LEVELS:
                errors.append("%s confidence must be high, medium or low" % identifier)
            section_text = "\n".join(block)
            evidence = sorted(
                set(re.findall(r"\bM[1-9][0-9]*\b", heading + " " + section_text)),
                key=lambda value: int(value[1:]),
            )
            for reference in evidence:
                if reference not in measurement_ids:
                    errors.append(
                        "%s cites %s, which is not in the Measurements table"
                        % (identifier, reference)
                    )
            record = {
                "id": identifier,
                "title": heading.strip("*_ "),
                "priority": priority,
                "confidence": confidence,
                "problem": parts.get("problem", ""),
                "fix": parts.get("fix", ""),
                "validation": parts.get("validation", ""),
                "evidence": evidence,
                "details": parts.get("problem", ""),
                "documentation": documentation_links(section_text),
            }
            present = (
                ", ".join(name.capitalize() for name, value in parts.items() if value)
                or "none"
            )
            for key in ("title", "problem", "fix", "validation"):
                if record[key]:
                    continue
                if key == "title":
                    errors.append("%s needs a title" % identifier)
                elif key in parts:
                    errors.append(
                        "%s has an empty **%s.** paragraph"
                        % (identifier, key.capitalize())
                    )
                else:
                    errors.append(
                        "%s needs a **%s.** paragraph; its labeled parts are %s"
                        % (identifier, key.capitalize(), present)
                    )
            findings.append(record)
            finding_ids.append(identifier)
    else:
        table = next(iter(tables(body)), None)
        position = columns(table[0], FINDING_COLUMNS) if table else {}
        missing = [
            name
            for name in ("id", "priority", "title", "fix", "validation")
            if name not in position
        ]
        if table is None or missing:
            errors.append(
                "Write each finding as a '### F1. <title>' subsection with **Priority:**, **Confidence:**, "
                "**Problem.**, **Fix.** and **Validation.** parts"
            )
        else:
            details = {}
            current = None
            for block in paragraphs(body):
                marker = re.match(r"(?:\*\*|###\s*)?(F[1-9][0-9]*)\b", block)
                if marker:
                    current = marker.group(1)
                    details[current] = block
                elif current:
                    details[current] += " " + block
            for row in table[1]:

                def cell(key):
                    return (
                        row[position[key]]
                        if key in position and position[key] < len(row)
                        else ""
                    )

                identifier = cell("id").strip("*` ")
                if not re.fullmatch(r"F[1-9][0-9]*", identifier):
                    errors.append(
                        "Finding ID %r must look like F1, F2, ..." % identifier
                    )
                    continue
                priority = cell("priority").strip("*` ").lower()
                confidence = cell("confidence").strip("*` ").lower() or None
                if priority not in LEVELS:
                    errors.append(
                        "%s priority must be high, medium or low" % identifier
                    )
                if confidence is not None and confidence not in LEVELS:
                    errors.append(
                        "%s confidence must be high, medium or low" % identifier
                    )
                row_text = " ".join(row) + " " + details.get(identifier, "")
                evidence = sorted(
                    set(re.findall(r"\bM[1-9][0-9]*\b", row_text)),
                    key=lambda value: int(value[1:]),
                )
                for reference in evidence:
                    if reference not in measurement_ids:
                        errors.append(
                            "%s cites %s, which is not in the Measurements table"
                            % (identifier, reference)
                        )
                documentation = documentation_links(row_text)
                record = {
                    "id": identifier,
                    "title": cell("title"),
                    "priority": priority,
                    "confidence": confidence,
                    "fix": cell("fix"),
                    "validation": cell("validation"),
                    "evidence": evidence,
                    "details": details.get(identifier),
                    "documentation": documentation,
                }
                for key in ("title", "fix", "validation"):
                    if not record[key]:
                        errors.append("%s needs a %s" % (identifier, key))
                findings.append(record)
                finding_ids.append(identifier)
    if not findings and status in ("complete", "inconclusive"):
        errors.append("A %s report needs at least one finding" % status)

    limitations = []
    body = section(found, "not established", "limitation", "unknown")
    if body is not None:
        limitations = [
            re.sub(r"^\s*(?:[-*+]|\d+[.)])\s+", "", line).strip()
            for line, fenced in zip(body, fence_flags(body))
            if not fenced and re.match(r"^\s*(?:[-*+]|\d+[.)])\s+\S", line)
        ]
    if status in ("inconclusive", "blocked") and not limitations:
        errors.append(
            "An %s report needs a '## Not established' section with at least one bullet"
            % status
        )
    next_steps = []
    body = section(found, "next step")
    if body is not None:
        next_steps = [block for block in paragraphs_keep_code(body)]
    if status == "blocked" and not next_steps:
        errors.append(
            "A blocked report needs a '## Next steps' section with the exact capture plan"
        )

    for kind, identifiers in (
        ("measurement", measurement_ids),
        ("finding", finding_ids),
    ):
        duplicates = sorted(
            {value for value in identifiers if identifiers.count(value) > 1}
        )
        if duplicates:
            errors.append("Duplicate %s IDs: %s" % (kind, ", ".join(duplicates)))
    return {
        "schema_version": 3,
        "generated_from": "report.md",
        "title": title,
        "status": status,
        "summary": summary,
        "setup": setup,
        "measurements": measurements,
        "findings": findings,
        "limitations": limitations,
        "next_steps": next_steps,
    }


def finding_subsections(lines):
    """('F1', title, body lines) for each '### F1. <title>' heading."""
    found, current = [], None
    for line, fenced in zip(lines, fence_flags(lines)):
        match = None if fenced else FINDING_HEADING.match(line.strip())
        if match:
            current = (match.group(1), match.group(2), [])
            found.append(current)
        elif current is not None:
            if not fenced and HEADING.match(line.strip()):
                current = None
            else:
                current[2].append(line)
    return found


def finding_parts(block):
    """Split a finding subsection at its bold labels; code blocks stay intact and hold no labels."""
    text = "\n".join(block)
    code, offset = [], 0
    for line, fenced in zip(block, fence_flags(block)):
        if fenced:
            code.append((offset, offset + len(line)))
        offset += len(line) + 1
    marks = [
        (m.start(), m.end(), PART_NAMES[(m.group(1) or m.group(2)).lower()])
        for m in PART.finditer(text)
        if not any(start <= m.start() <= end for start, end in code)
    ]
    parts = {}
    for index, (start, end, name) in enumerate(marks):
        stop = marks[index + 1][0] if index + 1 < len(marks) else len(text)
        value = text[end:stop].strip().strip("·|,;").strip()
        if name in parts:
            parts[name] += "\n" + value
        else:
            parts[name] = value
    return parts


def first_word(value):
    match = re.match(r"\W*([A-Za-z]+)", value or "")
    return match.group(1).lower() if match else ""


def paragraphs_keep_code(lines):
    """List items (or paragraphs when there is no list), with fenced code blocks kept with their item."""
    marker = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
    listed = any(marker.match(line) for line in lines)
    blocks, current = [], []
    for line, fenced in zip(lines, fence_flags(lines)):
        stripped = line.rstrip()
        if fenced:
            current.append(stripped.strip() if FENCE.match(stripped) else stripped)
            continue
        starts_item = bool(marker.match(stripped))
        blank = not stripped.strip()
        if starts_item or (blank and not listed):
            if current:
                blocks.append("\n".join(current).strip())
                current = []
        if starts_item:
            current.append(marker.sub("", stripped))
        elif not blank:
            current.append(stripped.strip())
        elif current and listed:
            current.append("")
    if current:
        blocks.append("\n".join(current).strip())
    return [block for block in blocks if block]


def verify_inputs(directory):
    """Compare the inputs recorded by triage with their current bytes."""
    record = Path(directory) / "inputs.json"
    if not record.is_file():
        return None
    try:
        files = json.loads(record.read_text()).get("files", [])
    except (OSError, ValueError):
        return {
            "recorded": None,
            "unchanged": None,
            "error": "inputs.json is unreadable",
        }
    changed, missing = [], []
    for row in files:
        path = Path(row.get("path", ""))
        if not path.is_file():
            missing.append(str(path))
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != row.get("sha256"):
            changed.append(str(path))
    return {
        "recorded": len(files),
        "unchanged": not changed and not missing,
        "changed": changed,
        "missing": missing,
    }


def check_links(text, base, errors):
    for label, target in LINK.findall(text):
        scheme = SCHEME.match(target)
        if scheme or target.startswith("//"):
            name = scheme.group(1).lower() if scheme else ""
            if name == "https":
                if not https_url(target):
                    errors.append("Malformed https link: " + target)
            elif name != "mailto":
                errors.append("Use an https link instead of: " + target)
            continue
        relative = re.split(r"[?#]", target, maxsplit=1)[0]
        if relative:
            path = Path(percent_decode(relative))
            if not (path if path.is_absolute() else base / path).exists():
                errors.append("Local link target does not exist: " + target)


def check(report_path, output_path=None, emit=False):
    errors = []
    report = Path(report_path)
    if report.suffix.lower() == ".json":
        return {
            "valid": False,
            "errors": ["Pass report.md; findings.json is written from it"],
            "written": None,
        }
    try:
        raw = report.read_bytes()
        if len(raw) > MAX_BYTES:
            raise ValueError("report exceeds %d bytes" % MAX_BYTES)
        text = raw.decode("utf-8")
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return {
            "valid": False,
            "errors": ["Cannot read report: %s" % exc],
            "written": None,
        }
    data = parse(text, errors)
    check_links(text, report.resolve().parent, errors)
    target = Path(output_path) if output_path else report.with_name("findings.json")
    written = None
    if not errors and emit:
        written = "stdout"
    elif not errors:
        if target.is_symlink() or target.resolve() == report.resolve():
            errors.append("Refusing to write findings.json over a link or the report")
        else:
            target.write_text(
                json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            written = str(target)
    counts = {
        "measurements": len(data["measurements"]),
        "findings": len(data["findings"]),
        "limitations": len(data["limitations"]),
    }
    result = {
        "valid": not errors,
        "errors": errors,
        "written": written,
        "counts": counts,
    }
    inputs = verify_inputs(report.resolve().parent)
    if inputs is not None:
        result["inputs"] = inputs
    if emit and not errors:
        result["findings"] = data
    return result


def stdout_file():
    """The path of the regular file that stdout is redirected to, or None for a pipe or a terminal."""
    try:
        descriptor = sys.stdout.fileno()
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            return None
        link = "/proc/self/fd/%d" % descriptor
        return os.path.realpath(link) if os.path.islink(link) else "a file (stdout)"
    except (OSError, ValueError, AttributeError):
        return None


def finished(result):
    """Say plainly that the deliverables are done, so the agent replies instead of rechecking them."""
    inputs = result.get("inputs") or {}
    if (
        not result["valid"]
        or Path(str(result.get("written") or "")).name != "findings.json"
    ):
        return None
    if inputs.get("unchanged") is False:
        return "report.md and findings.json are final, but an input changed after triage (inputs.changed): say so in the reply."
    return (
        "report.md and findings.json are final and consistent%s. Reply now; do not reopen, recheck or edit them."
        % ("; the inputs are unchanged" if inputs.get("unchanged") else "")
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("report", help="report.md to check")
    parser.add_argument(
        "--output", help="findings.json to write (default: next to the report)"
    )
    parser.add_argument(
        "--emit",
        action="store_true",
        help="Print findings.json to stdout for a shell redirect, and the check result to stderr",
    )
    args = parser.parse_args(argv)
    result = check(args.report, args.output, emit=args.emit)
    if args.emit:
        findings = result.pop("findings", None)
        if findings is not None:
            try:
                print(json.dumps(findings, indent=2, ensure_ascii=False))
                sys.stdout.flush()
                result["written"] = stdout_file() or "stdout"
            except BrokenPipeError:
                os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
                result["written"] = "stdout, closed by its reader before the end"
    note = finished(result)
    if note:
        result["next"] = note
    try:
        print(
            json.dumps(result, indent=2), file=sys.stderr if args.emit else sys.stdout
        )
        sys.stdout.flush()
    except BrokenPipeError:
        # The reader stopped early (for example "| head"); findings.json is already written.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
