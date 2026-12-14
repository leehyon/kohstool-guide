import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import process_changes as pipeline


class ProcessChangesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "guide"
        self.root.mkdir()
        self.source = Path(self.tmp.name) / "source.md"
        self.source.write_text("", encoding="utf-8")
        for name, value in {
            "SUMMARY_ROOT": self.root,
            "DATA_PATH": self.root / "data.json",
            "SUMMARY_README_PATH": self.root / "README.md",
            "ALL_GUIDE_PATH": self.root / "all_guide.md",
            "LAST_RUN_MANIFEST_PATH": self.root / ".last_run.json",
            "requests": object(),
        }.items():
            active = patch.object(pipeline, name, value)
            active.start()
            self.addCleanup(active.stop)
        repo = patch.object(pipeline, "_get_guide_repo_slug", return_value="example/guide")
        repo.start()
        self.addCleanup(repo.stop)

    def options(self, **overrides):
        values = {
            "backfill": False,
            "dry_run": False,
            "archive": False,
            "collection_readme_path": self.source,
            "max_new": 1,
            "heuristic": False,
            "fetch": False,
        }
        values.update(overrides)
        return pipeline.RunOptions(**values)

    def test_same_name_guides_remain_distinct_across_runs_and_retry(self):
        self.source.write_text(
            "- [Example - First](https://example.test/first)\n"
            "- [Example - Second](https://example.test/second)\n",
            encoding="utf-8",
        )

        def guide(name, url, page_text, heuristic):
            return pipeline.ToolGuideContent(
                tldr=url, scenarios=["scenario " * 100], pain_points=[],
                design_principles=[], categories=[], similar_tools=[], tags=[],
                platform=[],
            )

        fixed_time = datetime(2026, 12, 14, tzinfo=timezone.utc)
        with patch.object(pipeline, "datetime", wraps=datetime) as clock:
            clock.now.return_value = fixed_time
            with patch.object(pipeline, "generate_tool_guide_with_options", side_effect=guide):
                pipeline.process_tools(self.options())
                pipeline.process_tools(self.options())
                entries = pipeline.load_entries()
                self.assertEqual(len(entries), 2)
                self.assertFalse(entries[0].guide_filename)
                self.assertTrue(entries[1].guide_filename)
                paths = [
                    pipeline.get_guide_file_path(
                        entry.name, entry.timestamp, entry.month,
                        guide_filename=entry.guide_filename,
                    )
                    for entry in entries
                ]
                self.assertNotEqual(*paths)
                for entry, path in zip(entries, paths):
                    self.assertIn(f"- URL: {entry.url}", path.read_text(encoding="utf-8"))
                    self.assertIn(path.name, entry.guide_markdown)
                readme = (self.root / "README.md").read_text(encoding="utf-8")
                for entry, path in zip(entries, paths):
                    self.assertIn(f"]({entry.month}/{path.name}) - {entry.url}", readme)

                paths[1].unlink()
                with patch.object(pipeline, "get_text_content", return_value="content"):
                    pipeline.process_tools(self.options(retry_broken=True))
                self.assertIn(entries[1].url, paths[1].read_text(encoding="utf-8"))
                self.assertIn(entries[0].url, paths[0].read_text(encoding="utf-8"))
                manifest = json.loads((self.root / ".last_run.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["guide_paths"], [str(paths[1])])

    def test_same_second_collisions_keep_distinct_summaries(self):
        self.source.write_text(
            "- [Example - First](https://example.test/first)\n"
            "- [Example - Second](https://example.test/second)\n",
            encoding="utf-8",
        )

        def guide(name, url, page_text, heuristic):
            return pipeline.ToolGuideContent(
                tldr=url, scenarios=[], pain_points=[], design_principles=[],
                categories=[], similar_tools=[], tags=[], platform=[],
            )

        with patch.object(pipeline, "datetime", wraps=datetime) as clock:
            clock.now.return_value = datetime(2026, 12, 14, tzinfo=timezone.utc)
            with patch.object(pipeline, "generate_tool_guide_with_options", side_effect=guide):
                pipeline.process_tools(self.options(max_new=2))

        entries = pipeline.load_entries()
        readme = (self.root / "README.md").read_text(encoding="utf-8")
        for entry in entries:
            path = pipeline.get_guide_file_path(
                entry.name, entry.timestamp, entry.month,
                guide_filename=entry.guide_filename,
            )
            self.assertIn(f"]({entry.month}/{path.name}) - {entry.url}", readme)

    def test_collision_reserves_missing_existing_guide(self):
        old = pipeline.ToolGuideEntry(
            month="202612", name="Example", url="https://example.test/old",
            timestamp=1797206400,
        )
        new = pipeline.ToolGuideEntry(
            month=old.month, name=old.name, url="https://example.test/new",
            timestamp=old.timestamp,
        )
        path = pipeline.get_guide_file_path(new.name, new.timestamp, new.month)
        result = pipeline.IngestionResult(new, "", path, "")
        pipeline.assign_unique_guide_path(result, [old])
        self.assertNotEqual(result.guide_path, path)
        self.assertEqual(result.guide_path.name, new.guide_filename)

    def test_retry_limit_counts_attempts_and_failure_raises(self):
        entries = [
            pipeline.ToolGuideEntry(
                month="202612", name=f"Tool{i}", url=f"https://example.test/{i}",
                timestamp=1797206400,
            )
            for i in range(3)
        ]
        pipeline.save_entries(entries)
        with patch.object(pipeline, "retry_entry", side_effect=RuntimeError("unavailable")) as retry:
            with self.assertRaisesRegex(RuntimeError, "Failed to retry 1 broken entries"):
                pipeline.process_tools(self.options(retry_broken=True, max_new=1))
        self.assertEqual(retry.call_count, 1)

    def test_partial_retry_failure_also_raises(self):
        entries = [
            pipeline.ToolGuideEntry(
                month="202612", name=f"Tool{i}", url=f"https://example.test/{i}",
                timestamp=1797206400,
            )
            for i in range(2)
        ]
        pipeline.save_entries(entries)
        path = pipeline.get_guide_file_path(
            entries[0].name, entries[0].timestamp, entries[0].month
        )
        result = pipeline.IngestionResult(entries[0], "repaired", path, "")
        with patch.object(pipeline, "retry_entry", side_effect=[result, RuntimeError("unavailable")]) as retry:
            with self.assertRaisesRegex(RuntimeError, "Failed to retry 1 broken entries"):
                pipeline.process_tools(self.options(retry_broken=True, max_new=2))
        self.assertEqual(retry.call_count, 2)
        self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
