# zenodo publication guide

**aquarius lab, merlin numa** | [aquariuslab.org](https://aquariuslab.org/) | [github.com/aquariuslab](https://github.com/aquariuslab) | [github.com/libdense/softspace-local-ai](https://github.com/libdense/softspace-local-ai) | [@merlin_numa](https://x.com/merlin_numa) | [@aquariuslab](https://x.com/aquariuslab)

This repository is preconfigured for archival and doi minting on [zenodo](https://zenodo.org) as the paired local-ai publication alongside [`hyperfactor-ipr`](https://github.com/libdense/hyperfactored-ipr).

## included publication files

1. [`CITATION.cff`](../CITATION.cff): citation file format 1.2.0 metadata.
2. [`.zenodo.json`](../.zenodo.json): automatic zenodo ingest metadata (`aquarius lab`; `numa, merlin`, `apache-2.0`, `version: 1.0.0`).
3. [`paper/softspace_local_ai_preprint_v1.0.0.pdf`](softspace_local_ai_preprint_v1.0.0.pdf): print-ready dense-plates monograph with four verified bare-silicon benchmark plates (`plate i` to `plate iv`).
4. [`lean/`](../lean/): 21 standalone and chained pure-kernel `lean 4.37.1` proof modules (`363` declarations, `0 sorry`, `0` custom axioms).
5. [`specialists/vaults/`](../specialists/vaults/): bundled sealed `hwm1` specialist vaults (`178.8 kb`) ready out of the box.
6. [`scripts/setup_models.py`](../scripts/setup_models.py): one-command huggingface downloader and local slab configurator for `qwen4-35b-a3b`, `deepseek-v4.1-flash`, and `kimi-k3.1-pro`.

## pre-deposit verification

```sh
make clean && make cpu cuda wasm lean && make test
python3 -B -O scripts/verify_all.py
```
