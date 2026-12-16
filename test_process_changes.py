"""Tests for the guide pipeline.

The pipeline is exercised through its public functions with the network
calls patched out, so the tests never depend on Jina Reader or the LLM.
"""

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from guide_pipeline import config, indexes, normalize, pipeline, store
from guide_pipeline.models import RunOptions, ToolGuideEntry, ToolGuideContent


class PipelineTestCase(unittest.TestCase):
    """Base class that redirects every path to a temporary directory."""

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
            "SKIPPED_PATH": self.root / "skipped.json",
            "REPO_ROOT": self.root,
        }.items():
            active = patch.object(config, name, value)
            active.start()
            self.addCleanup(active.stop)
        repo = patch.object(store, "_get_guide_repo_slug", return_value="example/guide")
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

    @staticmethod
    def fake_guide(name, url, page_text, heuristic):
        return ToolGuideContent(
            tldr=url,
            scenarios=["scenario " * 100],
            pain_points=[],
            design_principles=[],
            categories=[],
            similar_tools=[],
            tags=[],
            platform=[],
        )


class GuideNamingTests(PipelineTestCase):
    def test_same_name_guides_remain_distinct_across_runs_and_retry(self):
        self.source.write_text(
            "- [Example - First](https://example.test/first)\n"
            "- [Example - Second](https://example.test/second)\n",
            encoding="utf-8",
        )

        fixed_time = datetime(2026, 12, 14, tzinfo=timezone.utc)
        with patch.object(pipeline, "datetime", wraps=datetime) as clock:
            clock.now.return_value = fixed_time
            with patch.object(
                pipeline, "generate_tool_guide_with_options", side_effect=self.fake_guide
            ):
                pipeline.process_tools(self.options())
                pipeline.process_tools(self.options())
                entries = store.load_entries()
                self.assertEqual(len(entries), 2)
                self.assertFalse(entries[0].guide_filename)
                self.assertTrue(entries[1].guide_filename)
                paths = [
                    store.get_guide_file_path(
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
                manifest = json.loads(
                    (self.root / ".last_run.json").read_text(encoding="utf-8")
                )
                self.assertEqual(manifest["guide_paths"], [str(paths[1])])

    def test_same_second_collisions_keep_distinct_summaries(self):
        self.source.write_text(
            "- [Example - First](https://example.test/first)\n"
            "- [Example - Second](https://example.test/second)\n",
            encoding="utf-8",
        )

        with patch.object(pipeline, "datetime", wraps=datetime) as clock:
            clock.now.return_value = datetime(2026, 12, 14, tzinfo=timezone.utc)
            with patch.object(
                pipeline, "generate_tool_guide_with_options", side_effect=self.fake_guide
            ):
                pipeline.process_tools(self.options(max_new=2))

        entries = store.load_entries()
        readme = (self.root / "README.md").read_text(encoding="utf-8")
        for entry in entries:
            path = store.get_guide_file_path(
                entry.name, entry.timestamp, entry.month,
                guide_filename=entry.guide_filename,
            )
            self.assertIn(f"]({entry.month}/{path.name}) - {entry.url}", readme)

    def test_collision_reserves_missing_existing_guide(self):
        old = ToolGuideEntry(
            month="202612", name="Example", url="https://example.test/old",
            timestamp=1797206400,
        )
        new = ToolGuideEntry(
            month=old.month, name=old.name, url="https://example.test/new",
            timestamp=old.timestamp,
        )
        path = store.get_guide_file_path(new.name, new.timestamp, new.month)
        result = pipeline.IngestionResult(new, "", path, "")
        pipeline.assign_unique_guide_path(result, [old])
        self.assertNotEqual(result.guide_path, path)
        self.assertEqual(result.guide_path.name, new.guide_filename)


class NonAsciiPathTests(PipelineTestCase):
    """The guide URL is percent-encoded while the file on disk is not."""

    def test_non_ascii_guide_file_is_found_on_disk(self):
        entry = ToolGuideEntry(
            month="202605", name="小遥账单", url="https://example.test/x",
            timestamp=1778465498,
        )
        guide_path = store.get_guide_file_path(entry.name, entry.timestamp, entry.month)
        self.assertEqual(guide_path.name, "2026-05-11-小遥账单.md")

        url = store.build_guide_markdown_blob_url(entry)
        self.assertIn("%E5%B0%8F", url)

        # The URL must resolve back to the file that is actually on disk.
        resolved = store.guide_path_from_url(url)
        self.assertEqual(resolved, guide_path)

    def test_validator_accepts_a_non_ascii_guide_file(self):
        entry = ToolGuideEntry(
            month="202605", name="小遥账单", url="https://example.test/x",
            timestamp=1778465498,
        )
        guide_path = store.get_guide_file_path(entry.name, entry.timestamp, entry.month)
        guide_path.parent.mkdir(parents=True, exist_ok=True)
        guide_path.write_text("x" * 800, encoding="utf-8")
        entry.guide_markdown = store.build_guide_markdown_blob_url(entry)

        data_path = self.root / "data.json"
        data_path.write_text(
            json.dumps([entry.to_dict()], ensure_ascii=False), encoding="utf-8"
        )

        from guide_pipeline.validate import find_problem_entries

        problems = find_problem_entries(data_path, [str(guide_path)])
        self.assertEqual(problems, [])

    def test_validator_resolves_guides_under_a_ci_checkout_root(self):
        # In CI the guide repository is checked out into a subdirectory,
        # so the guide pages sit next to the manifest rather than at the
        # root the pipeline resolves them against.
        entry = ToolGuideEntry(
            month="202605", name="邸报 Dibao", url="https://example.test/x",
            timestamp=1778465498,
        )
        guide_path = store.get_guide_file_path(entry.name, entry.timestamp, entry.month)
        guide_path.parent.mkdir(parents=True, exist_ok=True)
        guide_path.write_text("x" * 800, encoding="utf-8")
        entry.guide_markdown = store.build_guide_markdown_blob_url(entry)

        data_path = self.root / "data.json"
        data_path.write_text(
            json.dumps([entry.to_dict()], ensure_ascii=False), encoding="utf-8"
        )

        from guide_pipeline.validate import find_problem_entries

        checkout = self.root / "kohstool-guide"
        (checkout / guide_path.parent.name).mkdir(parents=True, exist_ok=True)
        (checkout / guide_path.parent.name / guide_path.name).write_text(
            "x" * 800, encoding="utf-8"
        )

        problems = find_problem_entries(
            data_path,
            [str(checkout / guide_path.parent.name / guide_path.name)],
            guide_root=checkout,
        )
        self.assertEqual(problems, [])


class RetryTests(PipelineTestCase):
    def test_retry_limit_counts_attempts_and_failure_raises(self):
        entries = [
            ToolGuideEntry(
                month="202612", name=f"Tool{i}", url=f"https://example.test/{i}",
                timestamp=1797206400,
            )
            for i in range(3)
        ]
        store.save_entries(entries)
        with patch.object(pipeline, "retry_entry", side_effect=RuntimeError("unavailable")) as retry:
            with self.assertRaisesRegex(RuntimeError, "Failed to retry 1 broken entries"):
                pipeline.process_tools(self.options(retry_broken=True, max_new=1))
        self.assertEqual(retry.call_count, 1)

    def test_partial_retry_failure_also_raises(self):
        entries = [
            ToolGuideEntry(
                month="202612", name=f"Tool{i}", url=f"https://example.test/{i}",
                timestamp=1797206400,
            )
            for i in range(2)
        ]
        store.save_entries(entries)
        path = store.get_guide_file_path(
            entries[0].name, entries[0].timestamp, entries[0].month
        )
        result = pipeline.IngestionResult(entries[0], "repaired", path, "")
        with patch.object(
            pipeline, "retry_entry", side_effect=[result, RuntimeError("unavailable")]
        ) as retry:
            with self.assertRaisesRegex(RuntimeError, "Failed to retry 1 broken entries"):
                pipeline.process_tools(self.options(retry_broken=True, max_new=2))
        self.assertEqual(retry.call_count, 2)
        self.assertFalse(path.exists())


class SkippedLinkTests(PipelineTestCase):
    """A link that cannot be fetched must not block the links behind it."""

    def test_failed_link_does_not_block_the_next_tool(self):
        self.source.write_text(
            "- [Broken](https://example.test/broken)\n"
            "- [Working](https://example.test/working)\n",
            encoding="utf-8",
        )

        def ingest(name, url, archive, heuristic, fetch):
            if "broken" in url:
                raise RuntimeError("failed to fetch page content")
            return _fake_ingestion(name, url)

        with patch.object(pipeline, "ingest_tool", side_effect=ingest):
            pipeline.process_tools(self.options(max_new=5))

        entries = store.load_entries()
        self.assertEqual([e.name for e in entries], ["Working"])

        skipped = store.load_skipped()
        self.assertIn("https://example.test/broken", skipped)
        self.assertEqual(skipped["https://example.test/broken"]["attempts"], 1)

    def test_link_is_skipped_after_repeated_failures(self):
        self.source.write_text(
            "- [Broken](https://example.test/broken)\n"
            "- [Working](https://example.test/working)\n",
            encoding="utf-8",
        )
        skipped = {
            "https://example.test/broken": {"name": "Broken", "attempts": config.MAX_SKIP_ATTEMPTS}
        }
        store.save_skipped(skipped)

        with patch.object(pipeline, "ingest_tool", side_effect=_fake_ingestion):
            pipeline.process_tools(self.options(max_new=5))

        entries = store.load_entries()
        self.assertEqual([e.name for e in entries], ["Working"])
        self.assertNotIn(
            "https://example.test/broken",
            [e.url for e in entries],
        )


def _fake_ingestion(name, url, archive=False, heuristic=False, fetch=False):
    """Build an IngestionResult without touching the network."""
    timestamp = int(datetime.now(timezone.utc).timestamp())
    month = datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime("%Y%m")
    entry = ToolGuideEntry(
        month=month,
        name=name,
        url=url,
        timestamp=timestamp,
        tags=[],
        categories=[],
        platform=[],
        tldr="tldr",
    )
    guide_path = store.get_guide_file_path(name=name, timestamp=timestamp, month=month)
    entry.guide_markdown = store.build_guide_markdown_blob_url(entry)
    return pipeline.IngestionResult(entry, "markdown", guide_path, "tldr")


class NormalizationTests(unittest.TestCase):
    def test_platform_aliases_fold_onto_the_canonical_spelling(self):
        self.assertEqual(normalize.normalize_platforms(["macOS", "MAC"]), ["Mac"])
        self.assertEqual(normalize.normalize_platforms(["win32"]), ["Windows"])
        self.assertEqual(normalize.normalize_platforms(["os x"]), ["Mac"])

    def test_unknown_platforms_are_dropped(self):
        self.assertEqual(
            normalize.normalize_platforms(["Mac", "Beos", "Symbian"]), ["Mac"]
        )

    def test_platform_order_is_preserved(self):
        # The order must survive a load/save round trip, otherwise every
        # catalogue update rewrites the array of every entry and the
        # incremental update turns into a full-file rewrite.
        self.assertEqual(
            normalize.normalize_platforms(["Linux", "Web", "Windows"]),
            ["Linux", "Web", "Windows"],
        )
        self.assertEqual(
            normalize.normalize_platforms(["Windows", "Linux", "Web"]),
            ["Windows", "Linux", "Web"],
        )

    def test_platform_normalization_is_idempotent(self):
        platforms = ["Linux", "macOS", "Windows", "Mac", "Web"]
        once = normalize.normalize_platforms(platforms)
        self.assertEqual(normalize.normalize_platforms(once), once)
        self.assertEqual(once, ["Linux", "Mac", "Windows", "Web"])

    def test_categories_keep_their_canonical_order(self):
        self.assertEqual(
            normalize.normalize_categories(
                ["Media & Creativity", "Developer Tools", "Unknown"]
            ),
            ["Developer Tools", "Media & Creativity"],
        )


class GuideUrlTests(PipelineTestCase):
    """The stored guide URL must survive a run without a git remote."""

    def test_stored_url_survives_when_the_repo_slug_is_unknown(self):
        entry = ToolGuideEntry(
            month="202603", name="Helix", url="https://helix.test/",
            timestamp=1773013808,
            guide_filename="2026-03-05-helix.md",
            guide_markdown=(
                "https://github.com/leehyon/kohstool-guide/blob/main/"
                "202603/2026-03-05-helix.md"
            ),
        )

        # Outside a git checkout the repository cannot be identified.
        with patch.object(store, "_get_guide_repo_slug", return_value=None):
            changed = store.refresh_guide_markdown_url(entry)

        self.assertFalse(changed)
        self.assertEqual(
            entry.guide_markdown,
            "https://github.com/leehyon/kohstool-guide/blob/main/"
            "202603/2026-03-05-helix.md",
        )

    def test_the_url_path_follows_a_renamed_guide_page(self):
        entry = ToolGuideEntry(
            month="202603", name="Deno Fresh", url="https://fresh.test/",
            timestamp=1773889342,
            guide_filename="2026-03-19-deno-fresh.md",
            guide_markdown=(
                "https://github.com/leehyon/kohstool-guide/blob/main/"
                "202603/2026-03-19-fresh.md"
            ),
        )

        with patch.object(store, "_get_guide_repo_slug", return_value=None):
            changed = store.refresh_guide_markdown_url(entry)

        self.assertTrue(changed)
        self.assertEqual(
            entry.guide_markdown,
            "https://github.com/leehyon/kohstool-guide/blob/main/"
            "202603/2026-03-19-deno-fresh.md",
        )


class CatalogueIncrementTests(PipelineTestCase):
    """The catalogue must only change when a tool actually changes."""

    def _write_catalogue(self, entries):
        payload = [entry.to_dict() for entry in entries]
        (self.root / "data.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    def test_reloading_an_unchanged_catalogue_rewrites_nothing(self):
        entries = [
            ToolGuideEntry(
                month="202603", name="Helix", url="https://helix.test/",
                timestamp=1773013808, tldr="编辑器",
                platform=["Linux", "Mac", "Windows"],
                categories=["Developer Tools"],
                tags=["Terminal Editor"],
            ),
            ToolGuideEntry(
                month="202603", name="Zed", url="https://zed.test/",
                timestamp=1773013908, tldr="编辑器",
                platform=["Windows", "Mac"],
                categories=["Developer Tools"],
                tags=["Editor"],
            ),
        ]
        self._write_catalogue(entries)
        before = (self.root / "data.json").read_text(encoding="utf-8")

        loaded = store.load_entries()
        store.save_entries(loaded)

        after = (self.root / "data.json").read_text(encoding="utf-8")
        self.assertEqual(before, after)

    def test_adding_one_tool_leaves_the_other_entries_untouched(self):
        first = ToolGuideEntry(
            month="202603", name="Helix", url="https://helix.test/",
            timestamp=1773013808, tldr="编辑器",
            platform=["Linux", "Mac", "Windows"],
            categories=["Developer Tools"],
            tags=["Terminal Editor"],
        )
        self._write_catalogue([first])

        loaded = store.load_entries()
        loaded.append(
            ToolGuideEntry(
                month="202604", name="Zed", url="https://zed.test/",
                timestamp=1775000000, tldr="另一个编辑器",
                platform=["Windows"], categories=["Developer Tools"], tags=["Editor"],
            )
        )
        store.save_entries(loaded)

        payload = json.loads((self.root / "data.json").read_text(encoding="utf-8"))
        self.assertEqual(len(payload), 2)
        # The pre-existing entry keeps its exact field values.
        self.assertEqual(payload[0]["name"], "Helix")
        self.assertEqual(payload[0]["Platform"], ["Linux", "Mac", "Windows"])
        self.assertEqual(payload[1]["name"], "Zed")


class IndexTests(PipelineTestCase):
    def test_monthly_index_links_resolve_to_the_file_on_disk(self):
        entry = ToolGuideEntry(
            month="202605", name="小遥账单", url="https://example.test/x",
            timestamp=1778465498, tldr="一句话总结",
        )
        content = indexes.build_monthly_index_markdown(
            "202605", [entry], {entry.identity(): "一句话总结"}
        )
        self.assertIn("(2026-05-11)", content)
        self.assertIn("%E5%B0%8F", content)


if __name__ == "__main__":
    unittest.main()
