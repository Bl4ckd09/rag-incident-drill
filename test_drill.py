from contextlib import redirect_stderr, redirect_stdout
from datetime import UTC, datetime, timedelta
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import bot
import drill


EXCERPT = "Title > Heading\n\n  Exact evidence.\n\n    indented line\n"


class DrillTest(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.runs = self.root / "runs"
        self.runs.mkdir()
        self.enterContext(patch.object(drill, "RUNS", self.runs))
        self.enterContext(patch.object(bot, "ROOT", self.root))
        self.index = self.enterContext(patch.object(bot, "read_index"))
        self.questions = {
            key: dict(id=key, set="fixed" if key <= 40 else "live", question=f"Question {chr(64 + key)}?",
                      kind={2: "changed", 3: "no_answer"}.get(
                          key, "normal" if key <= 40 else "live_usual" if key <= 50 else "live_new_topic"),
                      answer=f"Expected {chr(64 + key)}", source="guide.md", evidence="Exact evidence.")
            for key in range(1, 61)
        }
        (self.root / "questions.jsonl").write_text("".join(map(bot.json_line, self.questions.values())))
        self.healthy = {key: self.trace_row(key) for key in self.questions}
        for number in (1, 2):
            rows = self.healthy.copy()
            if number == 2:
                rows[1] = rows[1] | {"grade": "wrong"}
            self.write_trace(self.runs / f"healthy-{number}", rows.values())

    def trace_row(self, key):
        item = self.questions[key]
        hits = [dict(rank=i, chunk_id=f"chunk-{i}", page="guide.md" if i == 1 else f"other-{i}.md",
                     release="1.37", score=.75 / i) for i in range(1, 6)]
        return dict(id=key, kind=item["kind"], question=item["question"], answer=f"Bot {chr(64 + key)}",
                    grade="abstained" if key == 3 else "correct", grade_reason="A useful reason.", error=None,
                    retrieved=hits, sent_chunk_ids=["chunk-1"], context_words=7, input_tokens=100 if key <= 50 else 900,
                    index={"chunk_settings": bot.CHUNK_SETTINGS, "model": bot.MODEL}, query_model=bot.QUERY_MODEL,
                    system_prompt=bot.SYSTEM, prompt=json.dumps({"excerpts": [{"text": EXCERPT, "page": "guide.md"}]}))

    def write_trace(self, directory, rows):
        directory.mkdir(exist_ok=True)
        (directory / "trace.jsonl").write_text("".join(map(bot.json_line, rows)))

    def make_case(self, number, fault, rows=None):
        directory = self.runs / f"case-{number}"
        self.write_trace(directory, rows if rows is not None else (self.healthy[key] for key in range(1, 51)))
        (directory / ".fault").write_text(str(fault))
        return directory

    def cli(self, *args):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            status = drill.main(list(map(str, args)))
        return status, out.getvalue(), err.getvalue()

    def complete_stub(self, args, directory, questions):
        self.assertEqual(args.set, "drill")
        self.assertEqual(questions, self.questions)
        print(f"Internal fault: {args.fault}")
        print(f"Internal error detail: {args.fault}", file=sys.stderr)
        rows = (self.healthy[item["id"]] for item in bot.select_questions(args, questions))
        self.make_case(int(directory.name.split("-")[1]), args.fault, rows)

    def test_preflight_is_blind_and_does_not_allocate_case(self):
        for missing in (bot.RELEASE, "stale", "badchunks"):
            def read(name):
                if name == missing:
                    raise FileNotFoundError(f"private/{name}/vectors.npy")

            self.index.side_effect = read
            with patch.object(drill.secrets, "randbelow") as pick, patch.object(bot, "run_set") as run:
                status, out, err = self.cli("new")
                pick.assert_not_called()
                run.assert_not_called()
            self.assertEqual((status, err), (1, ""))
            self.assertIn("Missing or invalid index", out)
            self.assertNotIn(missing, out)
            self.assertEqual(drill.cases(), [])

    def test_runtime_failure_cannot_claim_ready_or_leak_paths(self):
        def fail(args, directory, questions):
            self.complete_stub(args, directory, questions)
            raise FileNotFoundError("private/stale/.fault")

        with patch.object(bot, "run_set", side_effect=fail):
            status, out, err = self.cli("new")
        self.assertEqual((status, err), (1, ""))
        self.assertIn("Missing run prerequisite", out)
        self.assertNotIn("stale", out)
        self.assertNotIn("ready", out)

    def test_new_never_prints_fault(self):
        for fail in (False, True):
            for fault in range(7):
                with self.subTest(fail=fail, fault=fault):
                    number = fault + (8 if fail else 1)

                    def fake(args, directory, questions):
                        self.assertEqual(args.fault, fault)
                        if not fail:
                            self.complete_stub(args, directory, questions)
                        else:
                            self.make_case(number, fault, [])
                            print(f"Internal fault: {fault}")
                            raise RuntimeError(f"Exception exposes .fault {fault}")

                    if fail and fault:
                        # Give each failure a fresh latest case number.
                        self.make_case(number - 1, 0)
                    with patch.object(bot, "run_set", side_effect=fake) as run, \
                         patch.object(drill.secrets, "randbelow", return_value=fault) as pick:
                        status, out, err = self.cli("new")
                    pick.assert_called_once_with(7)
                    run.assert_called_once()
                    self.assertEqual(err, "")
                    if fail:
                        self.assertEqual(status, 1)
                        self.assertEqual(out, f"Case {number} incomplete. 50 questions missing or failed.\n"
                                              "Rerun `uv run drill.py new` to resume.\n")
                    else:
                        self.assertEqual(status, 0)
                        self.assertEqual(out, f"Case {number} ready. Start with: uv run drill.py open {number}\n")

    def test_incompatible_partial_trace_is_preserved(self):
        directory = self.make_case(1, 5, [self.healthy[1] | {"system_prompt": "Old prompt"}])
        trace = directory / "trace.jsonl"
        before = trace.read_bytes()
        with patch.object(bot, "run_set", side_effect=self.complete_stub), \
             patch.object(drill.secrets, "randbelow", return_value=0):
            self.assertEqual(self.cli("new"), (0, "Case 2 ready. Start with: uv run drill.py open 2\n", ""))
        self.assertEqual(trace.read_bytes(), before)

    def test_new_resumes_latest_with_missing_and_failed_questions(self):
        fault = 6
        selected = [1, *range(2, 41), *sorted(bot.DRIFT_IDS)]
        rows = [self.healthy[key] for key in selected if key not in (1, 60)]
        rows.append(self.healthy[1] | {"grade": None, "error": "Fault 6 failed"})
        directory = self.make_case(9, fault, rows)
        with patch.object(bot, "run_set") as run, patch.object(drill.secrets, "randbelow") as pick:
            status, out, err = self.cli("new")
            self.assertEqual((status, err), (1, ""))
            self.assertIn("2 questions missing or failed", out)
            self.assertNotIn("ready", out)
            run.side_effect = self.complete_stub
            self.assertEqual(self.cli("new"), (0, "Case 9 ready. Start with: uv run drill.py open 9\n", ""))
        pick.assert_not_called()
        self.assertEqual([call.args[0].fault for call in run.call_args_list], [fault, fault])
        self.assertEqual([call.args[1] for call in run.call_args_list], [directory, directory])

    def test_unanswered_read_commands_are_blind(self):
        baseline = None
        for fault in range(7):
            with self.subTest(fault=fault):
                directory = self.make_case(1, fault)
                replies = []
                for command in (("results",), ("open", 1), ("list", 1), ("list", 1, "--bad"),
                                ("show", 1, 1), ("show", 1, 1, "--healthy"), ("stats", 1), ("results",)):
                    status, out, err = self.cli(*command)
                    self.assertEqual((status, err), (0, ""), command)
                    for forbidden in ("live_new_topic", "live_usual", "MiniLM", "bge", bot.SYSTEM,
                                      bot.UNGROUNDED_SYSTEM, "chunk_settings", ".fault", "uv run bot.py"):
                        self.assertNotIn(forbidden, out)
                    self.assertNotIn(str(fault), out.splitlines(), command)
                    self.assertNotIn("True cause:", out)
                    replies.append(out)
                if baseline is None:
                    baseline = replies[1:-1]
                else:
                    self.assertEqual(replies[1:-1], baseline)
                self.assertRegex(replies[0], r"(?m)^1\s+not opened$")
                self.assertRegex(replies[-1], r"(?m)^1\s+open$")
                for description in drill.CAUSES:
                    self.assertNotIn(description, replies[0] + replies[-1])
                self.assertRegex(replies[1], r"(?m)^Normal right\s+38, 37\s+38$")
                self.assertRegex(replies[1], r"(?m)^Live right\s+10, 10\s+10$")
                self.assertIn(EXCERPT, replies[4])
                self.assertEqual(replies[4], replies[5])
                self.assertEqual(replies[3], "")
                self.assertRegex(replies[6], r"(?m)^Mean input tokens\s+100.0, 100.0\s+100.0$")
                self.assertNotIn("release", replies[6].lower())
                (directory / "drill.json").unlink()

    def test_evidence_labels_and_healthy_lookup_outside_window(self):
        case = {key: self.healthy[key].copy() for key in [*range(1, 41), *sorted(bot.DRIFT_IDS)]}
        case[1] |= dict(grade="wrong")
        case[2] |= dict(grade="partly")
        case[4] |= dict(grade="abstained")
        case[5] |= dict(grade=None, error="Internal details: MiniLM")
        case[60] |= dict(answer="Case answer")
        directory = self.make_case(1, 6, reversed(case.values()))
        status, listing, err = self.cli("list", 1)
        self.assertEqual((status, err), (0, ""))
        self.assertEqual([line.split()[0] for line in listing.splitlines()],
                         [*map(str, range(1, 41)), *(f"L{i}" for i in range(1, 11))])
        self.assertEqual([line.split()[0] for line in self.cli("list", 1, "--bad")[1].splitlines()],
                         ["1", "2", "4", "5"])
        self.write_trace(directory, case.values())
        self.assertEqual(self.cli("list", 1)[1], listing)
        label = next(line.split()[0] for line in listing.splitlines() if line.endswith(self.questions[60]["question"]))
        self.write_trace(self.runs / "healthy-1", (row for key, row in self.healthy.items() if key != 60))
        status, show, err = self.cli("show", 1, label, "--healthy")
        self.assertEqual((status, err), (0, ""))
        self.assertIn(f"Bot answer: {self.healthy[60]['answer']}", show)
        self.assertIn("Bot answer: Case answer", self.cli("show", 1, label)[1])
        self.assertRegex(show, r"(?m)^1\s+guide.md\s+1.37\s+0.7500\s+yes$")
        self.assertRegex(show, r"(?m)^5\s+other-5.md\s+1.37\s+0.1500\s+no$")
        self.assertIn("Words sent: 7\nInput tokens: 900", show)
        opened = self.cli("open", 1)[1]
        self.assertRegex(opened, r"(?m)^Total wrong\s+0, 1\s+1$")
        self.assertRegex(opened, r"(?m)^Total docs don't say\s+0, 0\s+1$")
        self.assertEqual(self.cli("show", 1, "60")[0], 1)

    def test_clock_answer_and_results(self):
        start = datetime(2026, 1, 1, tzinfo=UTC)
        first = self.make_case(1, 2)
        second = self.make_case(2, 5)
        self.make_case(3, 4)
        status, out, err = self.cli("answer", 1, 2, "--why", "Evidence")
        self.assertEqual((status, out, err), (1, "", "Open the case before you answer.\n"))
        self.assertFalse((first / "drill.json").exists())
        with patch.object(drill, "datetime", wraps=datetime) as clock:
            clock.now.return_value = start
            self.assertEqual(self.cli("open", 1)[0], 0)
            self.assertEqual(self.cli("open", 2)[0], 0)
            clock.now.return_value = start + timedelta(minutes=2, seconds=30)
            self.assertEqual(self.cli("open", 1)[0], 0)
            self.assertEqual(self.cli("answer", 1, 2, "--why", "   ")[0], 1)
            status, out, err = self.cli("answer", 1, 2, "--why", "Evidence")
            self.assertEqual((status, err), (0, ""))
            self.assertIn("True cause: bad chunks", out)
            before = (first / "drill.json").read_text()
            self.assertEqual(json.loads(before), dict(opened_at=start.isoformat(),
                                 answer=dict(cause=2, why="Evidence", minutes=2.5, correct=True)))
            self.assertEqual(self.cli("answer", 2, 1, "--why", "Other evidence")[0], 0)
            self.assertFalse(json.loads((second / "drill.json").read_text())["answer"]["correct"])
            status, out, err = self.cli("answer", 1, 5, "--why", "Replacement")
            self.assertEqual((status, err), (1, ""))
            self.assertIn("Your answer: bad chunks", out)
            self.assertIn("Result: right in 2.50 minutes", out)
            self.assertNotIn("Replacement", out)
            self.assertEqual((first / "drill.json").read_text(), before)
        status, out, err = self.cli("results")
        self.assertEqual((status, err), (0, ""))
        self.assertRegex(out, r"(?m)^1\s+bad chunks\s+bad chunks\s+right\s+2.50$")
        self.assertRegex(out, r"(?m)^2\s+stale docs in the index\s+grounding rule removed from the prompt\s+wrong\s+2.50$")
        self.assertRegex(out, r"(?m)^3\s+not opened$")
        self.assertNotIn(drill.CAUSES[4], out)


if __name__ == "__main__":
    main()
