"""Verify the archived Colab output without running training or requiring CUDA."""
import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile
from colab_runner import protocol, sha, keys, run_path, validate_run

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        temp = Path(tmp).resolve()
        with zipfile.ZipFile(args.archive) as z:
            assert z.testzip() is None
            for member in z.infolist():
                target = (temp / member.filename).resolve()
                if temp not in target.parents:
                    raise ValueError(f"Unsafe archive entry: {member.filename}")
            z.extractall(temp)
        root = temp / "AMFLM_results"
        p = protocol(root)
        for filename, key in [("source_and_data.zip","bundle_sha256"), ("colab_runner.py","driver_sha256"), ("reviewer_config.yaml","base_config_sha256")]:
            if sha(root / filename) != p[key]:
                raise ValueError(f"Protocol hash mismatch: {filename}")
        if sha(Path(__file__).with_name("colab_runner.py")) != p["driver_sha256"]:
            raise ValueError("Local verifier does not match archived driver")
        expected = set()
        counts = Counter()
        for d,m,s in keys():
            run = run_path(root,d,m,s)
            if run.exists():
                validate_run(run,root,d,m,s)
                expected.add(run.resolve())
                counts[d] += 1
        marked = {p.parent.resolve() for p in root.rglob("COMPLETE.json")}
        if marked != expected:
            raise ValueError("Unexpected completion markers")
        print("Verified fits by dataset:", dict(counts))
        print("Total verified:", sum(counts.values()))
        print("Not executed under this protocol:", len(keys())-sum(counts.values()))
if __name__ == "__main__":
    main()
