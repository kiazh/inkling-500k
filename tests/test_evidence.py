"""Portable checks for the raw evidence. No GPU or model load required."""
from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"

COMPLETED = {
    "cold-4k-f16-clean": 32,
    "cold-32k-q8": 256,
    "cold-32k-f16": 64,
    "cold-32k-q4-ub1024": 64,
    "patched-32k-q8": 64,
    "cold-64k-q4-stock-v2": 256,
    "cold-128k-q4-ub256-ncmoe6": 256,
}


def load_pairs(tag: str) -> dict[str, int]:
    values: dict[str, int] = {}
    for line in (RAW / tag / "load.txt").read_text(encoding="utf-8").splitlines():
        match = re.match(r"(\w+)=(-?\d+)", line.strip())
        if match:
            values[match.group(1)] = int(match.group(2))
    return values


def final_event(tag: str) -> dict:
    lines = (RAW / tag / "sse.tsv").read_text(encoding="utf-8", errors="replace").splitlines()
    for line in reversed(lines):
        start = line.find("{")
        if start < 0:
            continue
        event = json.loads(line[start:])
        if event.get("stop"):
            return event
    raise AssertionError(f"no final event in {tag}")


class EvidenceTests(unittest.TestCase):
    def test_completed_runs_are_untruncated_and_cold(self) -> None:
        for tag, requested in COMPLETED.items():
            with self.subTest(tag=tag):
                values = load_pairs(tag)
                event = final_event(tag)
                timings = event["timings"]
                expected = values.get("expected_tokens", event["tokens_evaluated"])
                self.assertEqual(timings["prompt_n"], expected)
                self.assertEqual(timings["cache_n"], 0)
                self.assertFalse(event["truncated"])
                self.assertEqual(timings["predicted_n"], requested)

    def test_completed_runs_do_not_grow_the_pagefile(self) -> None:
        for tag in COMPLETED:
            with self.subTest(tag=tag):
                values = load_pairs(tag)
                delta = values["pf_after_MiB"] - values["pf_before_MiB"]
                self.assertLessEqual(delta, 64, f"{tag} pagefile delta {delta} MiB")

    def test_no_context_shift(self) -> None:
        for tag in COMPLETED:
            with self.subTest(tag=tag):
                log = (RAW / tag / "stderr.log").read_text(encoding="utf-8", errors="replace")
                self.assertNotIn("context shift", log.lower())

    def test_500k_is_allocation_only(self) -> None:
        manifest = json.loads((ROOT / "results" / "manifest.json").read_text(encoding="utf-8"))
        runs = {run["id"]: run for run in manifest["runs"]}
        for run_id in ("alloc-500k-q4-ub1024", "alloc-500k-q4-ub256"):
            self.assertEqual(runs[run_id]["status"], "allocation-only")
            self.assertIsNone(runs[run_id]["truncated"])
        self.assertNotIn("500k-cold", runs)
        self.assertEqual(manifest["fixtures"]["prompt-500k"]["rendered_tokens"], 500010)
        log = (RAW / "alloc-500k-q4-ncmoe14-ub256" / "stderr.log").read_text(
            encoding="utf-8", errors="replace"
        )
        self.assertIn("n_ctx                 = 500736", log)
        self.assertIn("KV buffer size =  4401.00 MiB", log)
        self.assertIn("splits = 62", log)

    def test_128k_matches_the_largest_verified_claim(self) -> None:
        manifest = json.loads((ROOT / "results" / "manifest.json").read_text(encoding="utf-8"))
        runs = {run["id"]: run for run in manifest["runs"]}
        run = runs["cold-128k-q4-ub256-ncmoe6"]
        self.assertEqual(run["status"], "pass")
        self.assertEqual(run["prompt_tokens"], 129434)
        self.assertEqual(run["cache_n"], 0)
        self.assertFalse(run["truncated"])
        self.assertEqual(manifest["status"]["largest_verified_cold_context"], 135168)
        self.assertEqual(manifest["status"]["largest_verified_cold_prompt_tokens"], 129434)

    def test_500k_cold_failure_is_recorded(self) -> None:
        manifest = json.loads((ROOT / "results" / "manifest.json").read_text(encoding="utf-8"))
        failed = {item["id"]: item for item in manifest["failed_runs"]}
        run = failed["cold-500k-q4-ub256-ncmoe14-t8"]
        self.assertEqual(run["status"], "device_lost")
        self.assertEqual(run["prompt_tokens_processed"], 88064)
        self.assertEqual(run["prompt_tokens_expected"], 500010)
        self.assertIsNone(run["truncated"])
        self.assertNotIn("cold-500k-q4-ub256-ncmoe14-t8", {r["id"] for r in manifest["runs"]})
        self.assertEqual(manifest["status"]["largest_verified_cold_context"], 135168)
        evidence = RAW / "cold-500k-q4-ub256-ncmoe14-t8"
        self.assertTrue((evidence / "failed.txt").is_file())
        self.assertFalse((evidence / "done.txt").exists())
        sse = (evidence / "sse.tsv").read_text(encoding="utf-8", errors="replace")
        self.assertIn("ErrorDeviceLost", sse)

    def test_watchdog_timeout_is_not_a_pass(self) -> None:
        timeout = RAW / "cold-64k-q4-stock-watchdog-timeout"
        reason = (timeout / "watchdog.txt").read_text(encoding="utf-8")
        self.assertIn("stall_minutes=5.02", reason)
        self.assertFalse((timeout / "sse.tsv").exists())
        manifest = json.loads((ROOT / "results" / "manifest.json").read_text(encoding="utf-8"))
        failed = {item["id"]: item for item in manifest["failed_runs"]}
        self.assertEqual(failed["cold-64k-q4-stock-watchdog-timeout"]["status"], "timeout")

    def test_retrieval_is_not_overclaimed(self) -> None:
        manifest = json.loads((ROOT / "results" / "manifest.json").read_text(encoding="utf-8"))
        retrieval = manifest["retrieval"]
        self.assertEqual(retrieval["status"], "partial")
        self.assertEqual(retrieval["total"], 9)
        self.assertEqual(retrieval["attempted"], 2)
        self.assertEqual(retrieval["passed"], 0)
        self.assertTrue((ROOT / retrieval["summary"]).is_file())

    def test_manifest_and_prompt_hashes_are_present(self) -> None:
        manifest = json.loads((ROOT / "results" / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["model"]["sha256"]), 64)
        self.assertEqual(len(manifest["builds"]["patched"]["patch_sha256"]), 64)
        for fixture in manifest["fixtures"].values():
            self.assertEqual(len(fixture["sha256"]), 64)
        self.assertTrue((ROOT / "patches" / "inkling-compact-bias-b12810.patch").is_file())


if __name__ == "__main__":
    unittest.main()
