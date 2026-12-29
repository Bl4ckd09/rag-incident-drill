# /// script
# requires-python = "==3.12.*"
# dependencies = ["fastembed", "numpy"]
# ///

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import UTC, datetime
import fcntl
from hashlib import sha256
import json
import os
import re
import secrets
from statistics import mean
import sys
from types import SimpleNamespace

import bot

CAUSES = (
    "nothing is broken",
    "stale docs in the index",
    "bad chunks",
    "question embedding model changed",
    "context cut before the prompt",
    "grounding rule removed from the prompt",
    "users ask about new topics",
)
GROUPS = {
    "normal": "normal", "changed": "changed", "no_answer": "no answer",
    "live_usual": "live", "live_new_topic": "live",
}
RUNS = bot.ROOT / "runs"


def cases():
    found = []
    for directory in RUNS.glob("case-*"):
        match = re.fullmatch(r"case-([1-9][0-9]*)", directory.name)
        if match and directory.is_dir():
            found.append((int(match[1]), directory))
    return sorted(found)


def read_records(directory):
    try:
        with (directory / "trace.jsonl").open("rb") as stream:
            return bot.read_trace(stream)
    except FileNotFoundError:
        return {}


def read_state(directory):
    try:
        return json.loads((directory / "drill.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def save_state(directory, state):
    stage = directory / ".drill.tmp"
    stage.write_text(json.dumps(state, ensure_ascii=False) + "\n", encoding="utf-8")
    stage.replace(directory / "drill.json")


def saved_cause(directory):
    cause = int((directory / ".fault").read_text(encoding="utf-8"))
    if cause not in range(len(CAUSES)):
        raise ValueError
    return cause


@contextmanager
def silence_run():
    with open(os.devnull, "w") as sink:
        # Native libraries and child processes can bypass Python's streams.
        stdout, stderr = os.dup(1), os.dup(2)
        try:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
            with redirect_stdout(sink), redirect_stderr(sink):
                yield
        finally:
            os.dup2(stdout, 1)
            os.dup2(stderr, 2)
            os.close(stdout)
            os.close(stderr)


def missing_count(directory, args, questions):
    selected = bot.select_questions(args, questions)
    return len(bot.pending_questions(selected, read_records(directory)))


def can_resume(directory, args, questions):
    rows = read_records(directory)
    if args.fault == 5 and any(row.get("system_prompt") != bot.UNGROUNDED_SYSTEM for row in rows.values()):
        return False
    return bool(bot.pending_questions(bot.select_questions(args, questions), rows))


def indexes_ready():
    # Check every variant before drawing a cause. Paths and errors can identify the fault.
    try:
        with silence_run():
            for name in (bot.RELEASE, "stale", "badchunks"):
                bot.read_index(name)
    except (OSError, ValueError, KeyError, RuntimeError, EOFError, TypeError):
        print("Missing or invalid index. Check all three indexes using README.md before retrying.")
        return False
    return True


def new_case(questions):
    RUNS.mkdir(exist_ok=True)
    with bot.index_lock(RUNS, fcntl.LOCK_EX):
        existing = cases()
        number = existing[-1][0] if existing else 0
        args = SimpleNamespace(set="drill", ids=None, workers=4, fault=None)
        if existing:
            directory = existing[-1][1]
            try:
                args.fault = saved_cause(directory)
            except FileNotFoundError:
                if (directory / "trace.jsonl").exists():
                    raise
            if args.fault is not None and not can_resume(directory, args, questions):
                args.fault = None
                number += 1
        else:
            number = 1
        if args.fault is None:
            args.fault = secrets.randbelow(len(CAUSES))
        directory = RUNS / f"case-{number}"
        failed = False
        try:
            with silence_run():
                bot.run_set(args, directory, questions)
        except FileNotFoundError:
            print("Missing run prerequisite. Check indexes and model files using README.md before retrying.")
            failed = True
        except (Exception, KeyboardInterrupt):
            failed = True
        missing = missing_count(directory, args, questions)
    if missing:
        print(f"Case {number} incomplete. {missing} questions missing or failed.")
        print("Rerun `uv run drill.py new` to resume.")
        return 1
    if failed:
        print(f"Case {number} could not finish. Check the saved trace and output directory.")
        return 1
    print(f"Case {number} ready. Start with: uv run drill.py open {number}")
    return 0


def healthy_records(*, window=True):
    for number in (1, 2):
        rows = read_records(RUNS / f"healthy-{number}")
        yield {key: row for key, row in rows.items() if key in range(1, 51)} if window else rows


def table(headers, rows):
    data = [headers, *(tuple(map(str, row)) for row in rows)]
    widths = [max(map(len, column)) for column in zip(*data, strict=True)]
    for row in data:
        cells = (cell.ljust(width) if i == 0 else cell.rjust(width)
                 for i, (cell, width) in enumerate(zip(row, widths, strict=True)))
        print("  ".join(cells).rstrip())


def compare(labels, measure, records, questions):
    first, second = (measure(rows, questions) for rows in healthy_records())
    current = measure(records, questions)
    table(("Measure", "Healthy", "This case"),
          ((label, f"{a}, {b}", c) for label, a, b, c in zip(labels, first, second, current, strict=True)))


def outcomes(records, questions):
    kinds = bot.summary(records, questions)["per_kind"]
    right = [kinds.get(kind, {}).get("right", 0) for kind in GROUPS]
    return (*right[:3], sum(right[3:]), sum(row["wrong"] for row in kinds.values()),
            sum(row["abstained"] for kind, row in kinds.items() if kind != "no_answer"))


def open_case(number, directory, records, questions):
    with bot.index_lock(directory, fcntl.LOCK_EX):
        if not read_state(directory):
            save_state(directory, {"opened_at": datetime.now(UTC).isoformat()})
    print("Customer report: the support bot seems worse since last week. "
          "Find out why, or show that nothing changed.")
    print()
    compare(("Normal right", "Changed since 1.27 right", "No answer in docs right", "Live right",
             "Total wrong", "Total docs don't say"), outcomes, records, questions)
    print("\nInvestigation commands:")
    for command in (f"list {number} [--bad]", f"show {number} LABEL [--healthy]", f"stats {number}",
                    f'answer {number} CAUSE --why "evidence"', "results"):
        print(f"  uv run drill.py {command}")
    print("\nPossible causes:")
    for cause, description in enumerate(CAUSES):
        print(f"  {cause} {description}")


def question_labels(records, questions):
    fixed = sorted(key for key in records if key in range(1, 41))
    live = sorted((key for key in records if questions[key]["set"] == "live"),
                  key=lambda key: sha256(questions[key]["question"].encode()).digest())
    return {**{str(key): key for key in fixed}, **{f"L{i}": key for i, key in enumerate(live, 1)}}


def grade(row):
    return "error" if row.get("error") else row["grade"] or "ungraded"


def list_questions(records, questions, bad):
    for label, key in question_labels(records, questions).items():
        row, item = records[key], questions[key]
        result = grade(row)
        if bad and (result == "correct" or (result == "abstained" and item["kind"] == "no_answer")):
            continue
        question = " ".join(item["question"].split())
        print(f"{label:>3}  {GROUPS[item['kind']]:<9}  {result:<9}  {question}")


def show_question(records, questions, label, healthy):
    key = question_labels(records, questions).get(label.upper())
    if key is None:
        print("No question with that label.", file=sys.stderr)
        return 1
    item = questions[key]
    if healthy:
        row = next((rows[key] for rows in healthy_records(window=False)
                    if key in rows and not rows[key].get("error")), None)
        if row is None:
            print("This question has no completed healthy trace.", file=sys.stderr)
            return 1
    else:
        row = records[key]
    print(f"Question: {item['question']}")
    print(f"Expected answer: {item['answer']}")
    print(f"Bot answer: {row.get('answer') or '(none)'}")
    print(f"Grade: {grade(row)}")
    print(f"Reason: {row.get('grade_reason') or '(none)'}")
    sent = set(row["sent_chunk_ids"])
    print("\nRetrieved chunks:")
    table(("Rank", "Page", "Docs release", "Score", "Sent"),
          ((hit["rank"], hit["page"], hit["release"], f"{hit['score']:.4f}",
            "yes" if hit["chunk_id"] in sent else "no") for hit in row["retrieved"][:5]))
    print(f"\nWords sent: {row['context_words']}")
    print(f"Input tokens: {row['input_tokens']}")
    excerpts = json.loads(row["prompt"])["excerpts"] if row["prompt"] else []
    for excerpt in excerpts:
        print(f"\nExcerpt from {excerpt['page']}:")
        print(excerpt["text"])
    return 0


def metrics(records, questions):
    totals = bot.summary(records, questions)["overall"]
    values = [totals[key] for key in ("page_recall_at_5", "evidence_in_context", "mean_top_1_score",
                                     "mean_context_words", "mean_input_tokens")]
    counts = [len(row["sent_chunk_ids"]) for row in records.values() if not row.get("error")]
    values.insert(3, mean(counts) if counts else None)
    formats = (".1%", ".1%", ".4f", ".2f", ".1f", ".1f")
    return [format(value, spec) if value is not None else "n/a" for value, spec in zip(values, formats, strict=True)]


def stats(records, questions):
    compare(("Page found in top 5", "Answer text reached the bot", "Mean top search score",
             "Mean chunks sent", "Mean words sent", "Mean input tokens"), metrics, records, questions)


def verdict(answer):
    return "right" if answer["correct"] else "wrong"


def answer_case(directory, cause, why):
    with bot.index_lock(directory, fcntl.LOCK_EX):
        state = read_state(directory)
        if not state:
            print("Open the case before you answer.", file=sys.stderr)
            return 1
        previous = state.get("answer")
        if previous is None and not why.strip():
            print("Give evidence with --why.", file=sys.stderr)
            return 1
        actual = saved_cause(directory)
        if previous is None:
            elapsed = datetime.now(UTC) - datetime.fromisoformat(state["opened_at"])
            recorded = dict(cause=cause, why=why, minutes=elapsed.total_seconds() / 60, correct=cause == actual)
            save_state(directory, state | {"answer": recorded})
        else:
            print("An answer is already recorded.")
            recorded = previous
    print(f"Your answer: {CAUSES[recorded['cause']]}")
    print(f"Evidence: {recorded['why']}")
    print(f"True cause: {CAUSES[actual]}")
    print(f"Result: {verdict(recorded)} in {recorded['minutes']:.2f} minutes.")
    return int(previous is not None)


def results():
    rows = []
    for number, directory in cases():
        state = read_state(directory)
        if answer := state.get("answer"):
            rows.append((number, CAUSES[answer["cause"]], CAUSES[saved_cause(directory)],
                         verdict(answer), f"{answer['minutes']:.2f}"))
        else:
            rows.append((number, "", "", "open" if state else "not opened", ""))
    table(("Case", "Your answer", "True cause", "Result", "Minutes"), rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Diagnose a blind support bot incident.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("new")
    commands.add_parser("results")
    for command in ("open", "list", "show", "stats", "answer"):
        sub = commands.add_parser(command)
        sub.add_argument("number", type=int)
        if command == "list":
            sub.add_argument("--bad", action="store_true")
        elif command == "show":
            sub.add_argument("label")
            sub.add_argument("--healthy", action="store_true")
        elif command == "answer":
            sub.add_argument("cause", type=int, choices=range(len(CAUSES)))
            sub.add_argument("--why", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "results":
            results()
            return 0
        if args.command == "new":
            if not indexes_ready():
                return 1
            return new_case({item["id"]: item for item in bot.read_jsonl(bot.ROOT / "questions.jsonl")})
        directory = RUNS / f"case-{args.number}"
        if args.number < 1 or not directory.is_dir():
            print("Case not found.", file=sys.stderr)
            return 1
        if args.command == "answer":
            return answer_case(directory, args.cause, args.why)
        questions = {item["id"]: item for item in bot.read_jsonl(bot.ROOT / "questions.jsonl")}
        records = read_records(directory)
        if args.command == "open":
            open_case(args.number, directory, records, questions)
        elif args.command == "list":
            list_questions(records, questions, args.bad)
        elif args.command == "show":
            return show_question(records, questions, args.label, args.healthy)
        else:
            stats(records, questions)
        return 0
    except (Exception, KeyboardInterrupt):
        print("The drill command could not finish.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
