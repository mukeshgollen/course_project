# Vendored Trajectron++ model code

Source: https://github.com/StanfordASL/Trajectron-plus-plus, commit `1031c7bd1a444273af378c1ec1dcca907ba59830`.
License: MIT (see `LICENSE`). Authors: Salzmann, Ivanovic, Chakravarty and Pavone.

Only the model files needed for a single agent without edges or a map are included.
Changes from upstream are limited to:

- import lines, rewritten as package-relative imports;
- the `DirectedEdge` import in `mgcvae.py`, replaced by `None` (edge encoding is off);
- `dynamics/__init__.py`, reduced to the modules that are included;
- `utils/matrix_utils.py`, moved to `matrix_utils.py`.

The additions for state-uncertainty propagation are in `../model.py`, as a subclass.
