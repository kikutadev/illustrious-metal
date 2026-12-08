#!/usr/bin/env python3
"""Check actual dual-CLIP outputs with one locally available SDXL checkpoint.

Run under the local GPU scheduler if applicable. No dependencies beyond Python.
All tensor dumps are temporary and removed on exit.
"""
import argparse
import array
import json
from pathlib import Path
import subprocess
import tempfile


def floats(path):
    values = array.array("f")
    values.frombytes(path.read_bytes())
    return values


def check():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--engine", type=Path, default=Path("target/release/illustrious-metal"))
    parser.add_argument("--tokenizer", type=Path, default=Path("assets/clip-tokenizer"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="illustrious-weight-check-") as tmp:
        root = Path(tmp)
        cases = {
            "plain": ("silver hair, dark red coat, watercolor (medium)", "blue coat, thick outlines"),
            "weighted": ("(silver hair:1.5), (dark red coat:0), watercolor (medium)", "(blue coat:0.5), thick outlines"),
            "unit": ("(silver hair:1), dark red coat, watercolor (medium)", "(blue coat:1), thick outlines"),
            "empty": ("", ""),
            "first": ("silver hair", "blue coat"),
            "second": ("(fine lineart:1.2)", "(thick outlines:0.8)"),
            "break": ("silver hair\nBREAK\n(fine lineart:1.2)", "blue coat\nBREAK\n(thick outlines:0.8)"),
        }
        for name, (pos, neg) in cases.items():
            profile = root / (name + "-profile.json")
            profile.write_text(json.dumps({"prompt": pos, "negative_prompt": neg}))
            subprocess.run([str(args.engine.resolve()), "clip", str(args.checkpoint.resolve()),
                            str(profile), str(args.tokenizer.resolve()), str(root / name),
                            "--direct-weight-read"], check=True,
                           stdout=subprocess.DEVNULL)

        for side, rows in [
            ("positive", {1: 1.5, 2: 1.5, 4: 0., 5: 0., 6: 0.}),
            ("negative", {1: .5, 2: .5}),
        ]:
            def path(case, suffix):
                return root / f"{case}-{side}-{suffix}"
            for case in ("weighted", "unit"):
                assert path(case, "ids.json").read_bytes() == path("plain", "ids.json").read_bytes(), (side, case, "ids")
                assert path(case, "pooled.f32").read_bytes() == path("plain", "pooled.f32").read_bytes(), (side, case, "pooled")
            assert path("unit", "context.f32").read_bytes() == path("plain", "context.f32").read_bytes()
            plain = floats(path("plain", "context.f32"))
            empty = floats(path("empty", "context.f32"))
            weighted = floats(path("weighted", "context.f32"))
            assert len(plain) == len(empty) == len(weighted) == 77 * 2048
            max_error = 0.0
            changed = set()
            for i, (a, b, c) in enumerate(zip(plain, empty, weighted)):
                row = i // 2048
                w = rows.get(row, 1.0)
                expected = a if w == 1 else b + w * (a - b)
                max_error = max(max_error, abs(c - expected))
                if a != c:
                    changed.add(row)
            assert changed == set(rows), (side, changed, rows)
            assert max_error < 1e-4, (side, max_error)
            print(f"{side}: token IDs and pooled unchanged, unit exact, changed rows={sorted(changed)}, max error={max_error:.8g}")

        for side in ("positive", "negative"):
            def read(case, suffix):
                return (root / f"{case}-{side}-{suffix}").read_bytes()
            actual = json.loads(read("break", "ids.json"))
            for encoder in ("l", "g"):
                expected = json.loads(read("first", "ids.json"))[encoder] + json.loads(read("second", "ids.json"))[encoder]
                assert actual[encoder] == expected, (side, encoder, "frame ids")
            assert read("break", "pooled.f32") == read("first", "pooled.f32")
            assert read("break", "context.f32") == read("first", "context.f32") + read("second", "context.f32")
            print(f"{side}: BREAK frames, weighted context and first-frame pooling exact")


if __name__ == "__main__":
    check()
