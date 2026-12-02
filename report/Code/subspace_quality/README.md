# subspace_quality

Run `python render.py` from this folder (or pass its absolute path).
Install the versions in `../requirements.txt` in your own Python environment.
The renderer reads only `data/`, checks all copied input hashes, and writes
`../../assets/subspace_quality/`. It never runs the original experiments.

`inputs.json` records original paths, sizes, and SHA-256 hashes. `original/`
contains the source plotting/experiment routines for reference; `plotting.py`
is the complete adapted renderer and its shared style, copied here so this
folder can be regenerated independently. `audit.json` records transformations
and numerical endpoints. Original caches were copied, never modified.

The legacy report cache does not include its original report renderer. The matching-schema precursor polynomial-capture routines are preserved in `original/`; the current renderer reproduces the copied measurements directly.
