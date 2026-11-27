
import _bootstrap
import argparse
from io import StringIO
import json
import logging
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

from progressive.checkpoints import trusted_load
from progressive.evaluation import RetrievalValidation, encoder_from_checkpoint


def method_configs(config, requested=None):
    methods = config.test.get('methods')
    if methods is None:
        if requested:
            raise ValueError('--methods requires named methods under test.methods in the YAML')
        yield 'default', config
        return
    if not OmegaConf.is_dict(methods) or not methods:
        raise ValueError('test.methods must map method names to nonempty path lists')
    if 'root_path' in config.test.data:
        raise ValueError('Use either test.methods or test.data.root_path')
    if requested:
        missing = set(requested) - set(methods)
        if missing:
            raise ValueError(f'Unknown methods: {sorted(missing)}; available: {list(methods)}')
    for name, roots in methods.items():
        if requested and name not in requested:
            continue
        if not OmegaConf.is_list(roots) or not roots or any(not isinstance(p, str) for p in roots):
            raise ValueError(f'test.methods.{name} must be a nonempty path list')
        selected = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
        del selected.test.methods
        selected.test.data.root_path = roots
        yield name, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', nargs='+', required=True)
    parser.add_argument('--configs', nargs='+', required=True,
                        help='Training validation YAML files, evaluated separately')
    parser.add_argument('--methods', nargs='+',
                        help='Evaluate only these YAML method names (default: all methods)')
    parser.add_argument('--batch_size', type=int,
                        help='Override YAML batch_size (default: 128)')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output', required=True, help='JSON output path; also writes a .log file')
    args = parser.parse_args()
    if (args.batch_size is not None and args.batch_size < 1) or args.num_workers < 0:
        parser.error('batch_size must be positive and num_workers must be nonnegative')
    output = Path(args.output)
    if output.suffix.lower() != '.json':
        parser.error('--output must end in .json')
    output.parent.mkdir(parents=True, exist_ok=True)
    log_path = output.with_suffix('.log')
    logging.basicConfig(
        level=logging.INFO,
        format="Testing: %(asctime)s-%(message)s",
        handlers=[logging.FileHandler(log_path, mode="w", encoding="utf-8")],
    )
    logging.info("Manifest: %s   Device: %s", args.manifest, args.device)
    torch.set_num_threads(2)
    raw = Path(args.manifest).read_bytes()
    manifest = json.loads(raw)
    gallery, queries = manifest["gallery"], manifest["queries"]
    if not gallery or not queries:
        raise ValueError("Gallery and queries must be nonempty")
    root = Path(args.data_root).resolve()
    gallery_paths = {str((root / r["path"]).resolve()) for r in gallery}
    if any(str((root / q["path"]).resolve()) in gallery_paths for q in queries):
        raise ValueError("Gallery and query may not contain the exact same image")
    # Reject duplicate bytes even when files have different names.
    gallery_hashes = {hashlib.sha256((root / r["path"]).read_bytes()).digest() for r in gallery}
    if any(
        hashlib.sha256((root / q["path"]).read_bytes()).digest() in gallery_hashes for q in queries
    ):
        raise ValueError("Duplicate image content in gallery and queries")
    identities = sorted({str(r["identity"]) for r in gallery})
    if len(identities) < 2:
        raise ValueError("Gallery must contain at least two identities")
    for q in queries:
        target = str(q.get("target_id", q.get("identity")))
        if target not in identities or ("source_id" in q and str(q["source_id"]) not in identities):
            raise ValueError("Gallery must contain query Target and Source identities")
        if "source_id" in q and str(q["source_id"]) == target:
            raise ValueError("Fake Target and Source must be different")
    report = {
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "note": "Full-image CLS retrieval: Real encoder for gallery/Real queries, Student for Fake queries.",
        "checkpoints": {},
    }
    for checkpoint in args.checkpoints:
        logging.info("Checkpoint: %s", checkpoint)
        state = trusted_load(checkpoint)
        model = encoder_from_checkpoint(state, args.device)
        fake_model = (
            encoder_from_checkpoint(state, args.device, role="student")
            if "real_encoder" in state
            else None
        )
        del state
        gfeats = extract_rows(model, gallery, root, args.device, "Gallery")
        clean = extract_rows(
            model, queries, root, args.device, "Queries (clean)", fake_model=fake_model
        )
        identity_index = {identity: index for index, identity in enumerate(identities)}
        gallery_labels = torch.tensor([identity_index[str(row["identity"])] for row in gallery])
        gallery_features = torch.stack(gfeats)
        centers = torch.zeros(len(identities), gallery_features.shape[1])
        centers.index_add_(0, gallery_labels, gallery_features)
        centers = F.normalize(centers, dim=1)
        result = {}
        for mode in args.modes:
            qfeats = (
                clean
                if mode == "clean"
                else extract_rows(
                    model,
                    queries,
                    root,
                    args.device,
                    f"Queries ({mode})",
                    args.parsing_root,
                    mode,
                    args.mask_bank,
                    fake_model,
                )
            )
            result[mode] = {
                "identity": retrieval_metrics(qfeats, clean, centers, identities, queries, mode)
            }
        report["checkpoints"][str(Path(checkpoint).resolve())] = result
        del model, fake_model
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    logging.info('Saved results: %s  Log: %s', output, log_path)


if __name__ == '__main__':
    main()
