"""Download public V* data and materialize the fixed extraction images."""

import argparse
from collections import defaultdict
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download
from viscot_steer.data import MANIFEST, VSTAR, extraction_samples, read_jsonl, vstar_samples


def prepare_extraction(output, parquet_root):
    import pyarrow.parquet as pq
    from tqdm import tqdm

    files = defaultdict(dict)
    for row in read_jsonl(MANIFEST):
        files[row["source_file"]][row["source_row_index"]] = row["image_path"]

    for name, wanted in files.items():
        missing = {index: output / path for index, path in wanted.items() if not (output / path).is_file()}
        if not missing:
            continue
        path = parquet_root / name if parquet_root else hf_hub_download(
            "ChenShawn/DeepEyes-Datasets-47k", name, repo_type="dataset", revision="5546681"
        )
        parquet = pq.ParquetFile(path)
        offset = 0
        with tqdm(total=len(missing), desc=name) as progress:
            for group in range(parquet.num_row_groups):
                size = parquet.metadata.row_group(group).num_rows
                indices = [index for index in missing if offset <= index < offset + size]
                if indices:
                    images = parquet.read_row_group(group, columns=["images"]).column(0)
                    for index in indices:
                        dest = missing.pop(index)
                        data = images[index - offset].as_py()[0]["bytes"]
                        if not data:
                            raise ValueError(f"Missing image bytes in {name}, row {index}")
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        temporary = dest.with_suffix(".tmp")
                        temporary.write_bytes(data)
                        temporary.replace(dest)
                        progress.update(1)
                offset += size
                if not missing:
                    break
        if missing:
            raise ValueError(f"{name} is missing {len(missing)} manifest rows")
    print(f"Extraction images ready: {len(extraction_samples(MANIFEST, output))}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("all", "extraction", "vstar"), default="all")
    parser.add_argument("--extraction-root", type=Path, default=MANIFEST.parent)
    parser.add_argument("--parquet-root", type=Path)
    parser.add_argument("--vstar-root", type=Path, default=VSTAR)
    args = parser.parse_args()
    if args.dataset in {"all", "extraction"}:
        prepare_extraction(args.extraction_root, args.parquet_root)
    if args.dataset in {"all", "vstar"}:
        snapshot_download("craigwu/vstar_bench", repo_type="dataset", revision="d9ae62c",
                          local_dir=args.vstar_root, allow_patterns=["direct_attributes/*", "relative_position/*"])
        print(f"V* test samples ready: {len(vstar_samples(args.vstar_root))}")


if __name__ == "__main__":
    main()
