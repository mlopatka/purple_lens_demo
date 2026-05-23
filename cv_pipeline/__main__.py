from __future__ import annotations

import argparse
import json
from pathlib import Path

from cv_pipeline.pipeline import run_pipeline


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="CV pipeline: extract → skills → summarize → score")
    parser.add_argument(
        "cv",
        type=Path,
        help="Path to CV (.pdf or .txt)",
    )
    parser.add_argument(
        "--gold",
        type=Path,
        default=root / "data" / "gold_standard_job.json",
        help="Gold-standard job JSON",
    )
    parser.add_argument(
        "--taxonomy",
        type=Path,
        default=root / "data" / "skills_taxonomy.json",
        help="Skills taxonomy JSON",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full result as JSON",
    )
    args = parser.parse_args()

    result = run_pipeline(args.cv, args.gold, args.taxonomy)
    if args.json:
        print(json.dumps(result, indent=2))
        return

    print("=== Summary ===")
    print(result["summary"])
    print("\n=== Skills (flat) ===")
    print(", ".join(result["skills"]["flat_skills"]) or "(none)")
    print("\n=== Score ===")
    s = result["score"]
    print(f"Overall fit: {s['overall_fit_0_1']}")
    print(f"Must-have coverage: {s['must_have_coverage']} — {s['matched_must_have']}")
    print(f"Missed must-have: {s['missed_must_have']}")


if __name__ == "__main__":
    main()
