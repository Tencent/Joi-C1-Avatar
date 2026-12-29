"""Assemble a local, allowlisted HF release directory. Never publish or modify a source repository."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from bundle_paths import MODEL_ROOT  # noqa: E402
from profiles import CHECKPOINT_NAME, MANIFEST, RECAVSR_DIR_NAME, TAEH3_NAME  # noqa: E402


def release_files(cases, *, include_recavsr720: bool = False):
    files = {
        CHECKPOINT_NAME: MANIFEST["core"][CHECKPOINT_NAME],
        TAEH3_NAME: MANIFEST["core"][TAEH3_NAME],
    }
    if include_recavsr720 and "recavsr720" in MANIFEST:
        for name, meta in MANIFEST["recavsr720"].items():
            files[name] = meta
    for case in cases:
        name = f"cache/validation/sample-{int(case):08d}.pt"
        files[name] = MANIFEST["samples"][name]
    return files


MODEL_LICENSE_CANDIDATES = ("LICENSE-Model.txt", "licenses/MiniMax-H3.txt")


def resolve_model_license(root: Path = ROOT) -> Path:
    """Return the preferred model license file with fallback to the upstream H3 text."""
    for rel in MODEL_LICENSE_CANDIDATES:
        candidate = root / rel
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No model license file found under {root}")


def write_metadata(bundle, files):
    shutil.copyfile(ROOT / "docs/gallery/joi-avatar.webp", bundle / "joi-avatar.webp")
    qr = ROOT / "docs/gallery/wechat_group_qr.jpg"
    if qr.is_file():
        shutil.copyfile(qr, bundle / "wechat_group_qr.jpg")
    # The model package carries the model agreement, independently of the code license.
    model_license = resolve_model_license()
    shutil.copyfile(model_license, bundle / "LICENSE")
    if (ROOT / "LICENSE-Model.txt").is_file():
        shutil.copyfile(ROOT / "LICENSE-Model.txt", bundle / "LICENSE-Model.txt")
    if (ROOT / "LICENSE_Code.txt").is_file():
        shutil.copyfile(ROOT / "LICENSE_Code.txt", bundle / "LICENSE_Code.txt")
    shutil.copyfile(ROOT / "licenses/MiniMax-H3-NOTICE.txt", bundle / "NOTICE")
    if any(name.startswith(RECAVSR_DIR_NAME + "/") for name in files):
        recavsr_lic = ROOT / "avatar/h3/recavsr/LICENSE"
        if recavsr_lic.is_file():
            dst_lic = bundle / RECAVSR_DIR_NAME / "LICENSE"
            dst_lic.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(recavsr_lic, dst_lic)
    (bundle / "manifest.json").write_text(json.dumps(files, indent=2) + "\n", encoding="utf8")
    (bundle / ".gitattributes").write_text(
        "*.safetensors filter=lfs diff=lfs merge=lfs -text\n"
        "*.pt filter=lfs diff=lfs merge=lfs -text\n"
        "joi-avatar.webp filter=lfs diff=lfs merge=lfs -text\n",
        encoding="ascii",
    )
    listing = "\n".join(f"- `{name}`" for name in files)
    card = Path(__file__).with_name("model_card.md").read_text(encoding="utf8")
    (bundle / "README.md").write_text(card.replace("<!-- MODEL_FILES -->", listing), encoding="utf8")


def stage(source, destination, cases, *, include_recavsr720: bool = False):
    files = release_files(cases, include_recavsr720=include_recavsr720)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Use a new, empty destination path: {destination}")
    if destination.is_relative_to(ROOT) or destination.is_relative_to(source):
        raise ValueError("Use a destination outside the checkout and the model directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".joi-") as temp:
        bundle = Path(temp) / "release"
        for name, (size, expected) in files.items():
            src, dst = source / name, bundle / name
            if not src.is_file() or src.stat().st_size != size:
                raise ValueError(f"Missing or incomplete {src}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            with dst.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"SHA-256 mismatch for {src}")
        write_metadata(bundle, files)
        bundle.rename(destination)
    return sum(size for size, _ in files.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, default=MODEL_ROOT)
    parser.add_argument("--out", type=Path, required=True, help="New directory, outside both source trees")
    parser.add_argument(
        "--case",
        choices=("01", "04", "09", "12"),
        action="append",
        default=[],
        help="Optionally include a cached example cleared for redistribution. Repeatable.",
    )
    parser.add_argument(
        "--include-recavsr720",
        action="store_true",
        help="Also stage the Apache-2.0 ReCaVSR-5B 720p weights (weights/recavsr_720p/*).",
    )
    args = parser.parse_args()
    size = stage(
        args.model_root.resolve(),
        args.out.resolve(),
        args.case,
        include_recavsr720=args.include_recavsr720,
    )
    print(f"Staged {size / 2**30:.2f} GiB of model data in {args.out}. Nothing uploaded.")
