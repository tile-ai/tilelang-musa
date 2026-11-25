"""Select migrated MP31 workloads; execute and report each through pytest.

Usage: python -m testing.musa.mp31.benchmark.runner --source mate --list
       python -m testing.musa.mp31.benchmark.runner --cases mate::gdn_decode_b1_h8_16_d128_bf16 -- --junitxml=result.xml

The catalog retains source identities, not performance baselines. Listing a
case does not assert it has passed. Numerical checks stay in the corresponding
operator test; no aggregate result is reused to mark unexecuted cases passed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_cases() -> list[dict[str, str]]:
    return json.loads(Path(__file__).with_name("cases.json").read_text())["cases"]


def select_cases(source: str = "all", names: list[str] | None = None) -> list[dict[str, str]]:
    if source not in {"all", "mate", "modelops", "tilekernels"}:
        raise ValueError(f"unknown benchmark source: {source}")
    candidates = [case for case in load_cases() if source == "all" or case["source"] == source]
    if names is None:
        return candidates
    selected = set()
    for name in names:
        matches = [i for i, case in enumerate(candidates) if name in {case["name"], f"{case['source']}::{case['name']}"}]
        if not matches:
            raise ValueError(f"unknown benchmark case for source {source}: {name}")
        if len(matches) != 1:
            raise ValueError(f"ambiguous benchmark case; use source::name: {name}")
        selected.add(matches[0])
    return [case for i, case in enumerate(candidates) if i in selected]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("all", "mate", "modelops", "tilekernels"), default="all")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--list", action="store_true", help="list original identities and migrated node IDs without importing kernels")
    args, forwarded = parser.parse_known_args(argv)
    if forwarded[:1] == ["--"]:
        forwarded = forwarded[1:]
    try:
        cases = select_cases(args.source, args.cases)
    except ValueError as error:
        parser.error(str(error))
    if args.list:
        if forwarded:
            parser.error("pytest arguments cannot be combined with --list")
        for case in cases:
            print(f"{case['source']}::{case['name']}\t{case['nodeid']}")
        return 0

    import pytest

    # In-process pytest preserves the caller's isolated package/native imports.
    # Pytest reports the actual outcome and offers --junitxml for CI consumers.
    return int(pytest.main([*[case["nodeid"] for case in cases], *forwarded]))


if __name__ == "__main__":
    raise SystemExit(main())
