"""Fetch the recommended models from a Hugging Face repository and switch to them between matches.

Run it once a day from a scheduler. host.json names the files:

  "models": {"hf_repo": "<owner>/DeepJunqi", "revision": "main", "dir": "models",
             "weights": "<path of the move network in the repo>", "belief": "<path of the belief network>"}

Each file is downloaded (huggingface_hub keeps a cache), copied to models/<name>-<sha256 prefix><suffix>, and
compared with the file the server uses now. When something changed, set_models.switch load-checks the new
config, waits for a gap between matches and restarts the server. Nothing changes when the repository still
holds the deployed files.

Usage: python tools/update_model.py [--host-config host.json] [--dry-run] [--max-wait SECONDS]
Needs: pip install huggingface_hub
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

from hostctl import host_from_argv
from set_models import LOG, switch


def sha256(path):
  digest = hashlib.sha256()
  with Path(path).open("rb") as handle:
    for block in iter(lambda: handle.read(1 << 20), b""):
      digest.update(block)
  return digest.hexdigest()


def fetch(h, key):
  from huggingface_hub import hf_hub_download

  models = h.models
  cached = Path(hf_hub_download(models["hf_repo"], models[key], revision=models.get("revision", "main")))
  digest = sha256(cached)
  folder = h.file(models.get("dir", "models"))
  folder.mkdir(parents=True, exist_ok=True)
  name = Path(models[key])
  target = folder / f"{name.stem}-{digest[:12]}{name.suffix}"
  if not target.exists() or sha256(target) != digest:
    shutil.copy2(cached, target)
  return target, digest


def main():
  h = host_from_argv()
  parser = argparse.ArgumentParser()
  parser.add_argument("--dry-run", action="store_true")
  parser.add_argument("--max-wait", type=float, default=10800)
  args = parser.parse_args()
  if not h.models.get("hf_repo"):
    h.log(LOG, "host.json has no models.hf_repo; nothing to do")
    return 1
  try:
    config = json.loads(h.config.read_text(encoding="utf-8"))
    inference = config.get("inference", {})
    changes = {}
    for key, config_key in (("weights", "weights"), ("belief", "belief_weights")):
      if not h.models.get(key):
        continue
      target, digest = fetch(h, key)
      current = inference.get(config_key)
      current_path = h.config.parent / current if current else None
      if current_path is not None and current_path.is_file() and sha256(current_path) == digest:
        continue
      changes[config_key] = str(target)
    if not changes:
      h.log(LOG, f"no update: {h.models['hf_repo']} still holds the deployed files")
      return 0
    label = " ".join(f"{key}={Path(value).name}" for key, value in changes.items())
    h.log(LOG, f"candidate from {h.models['hf_repo']}: {label}")
    if args.dry_run:
      return 0
    return switch(h, changes, args.max_wait, label)
  except Exception as exc:
    h.log(LOG, f"update failed: {exc!r}")
    return 1


if __name__ == "__main__":
  sys.exit(main())
