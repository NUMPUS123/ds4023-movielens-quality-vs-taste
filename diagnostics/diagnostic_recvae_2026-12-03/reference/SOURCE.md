# Reference RecVAE source (provenance)

- **Paper:** Shenbin, Alekseev, Tutubalina, Malykh, Nikolenko. "RecVAE: A New Variational Autoencoder for Top-N Recommendations with Implicit Feedback", WSDM 2020. arXiv:1912.11160 (read as the arXiv HTML, v1), DOI 10.1145/3336191.3371831.
- **Authors' implementation:** https://github.com/ilya-shenbin/RecVAE
  - **Pinned revision:** `master` at commit `05fdd528a3c973bc125ad001cdf34af526ad78d9` (2024-06-04, "naming fixed"). This is the reference implementation followed here.
  - The repository README says this current model is "slightly different" from the paper and points to the `wsdm` branch (commit `95c531ad751e18b929d54f6e4781c3abd97af904`, a notebook). Both were inspected. Both use the same encoder (5 densely connected layers, swish, LayerNorm, L2-normalised input, input dropout), a linear softmax decoder, β = γ·|x_u|, and alternating encoder/decoder training. In `wsdm`, the "old posterior" prior component is a per-training-user stored embedding; in `master`, it is a frozen copy of the encoder (`encoder_old`), refreshed after every encoder phase. Mixture weights are 3/20, 3/4 and 1/10 in `master`. In `wsdm` they are 1/5 − 1/20, 4/5 − 1/20 and 1/10, which equal the same values.
  - **Licence:** Apache License 2.0 (`authors_master_05fdd528/LICENSE`). The files in `authors_master_05fdd528/` are unmodified copies of the pinned revision, kept for provenance and comparison only; they are not imported or executed. `../recvae.py` is a re-implementation that adapts `model.py` and the training loop of `run.py` (see its header and DESIGN.md §3 and §9).
  - **Original dependency pins** (`wsdm` branch `requirements.txt`): torch 1.0.0, numpy 1.16.2, scipy 1.2.1, pandas 0.22.0. `master` has no requirements file.
- **Environment used here:** isolated venv `~/venvs/ds4023_recvae` (Python 3.13.13 from miniforge; numpy 2.5.5, scipy 1.18.1, pandas 3.1.1, torch 2.15.0, CPU only). These match the versions of the earlier diagnostics, and the full list is in `../environment_pip_freeze.txt`. The project's own environment was not modified.

## sha256 of the copied reference files

    c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4  authors_master_05fdd528/LICENSE
    f0218bb7f8c1de85f5ec1633def38fc3f8ecb28c873ac536230bb2cab627e84c  authors_master_05fdd528/README.md
    a9564e00009e2599eb15209be25e86bd0a32ad7f6491323587befb351106f2a0  authors_master_05fdd528/model.py
    464266c274550c156ecd5fad3169c802465559022b5ea49d0d3f194ebd590e82  authors_master_05fdd528/preprocessing.py
    dc874742251ba4b82b5d10eed376de365dfe46d054906cfcabf5e715bdb3f17e  authors_master_05fdd528/run.py
    7ea5040f3d30b6870152daa95d2d90727c6f80c938c4a53e6e3e04a002de7e05  authors_master_05fdd528/utils.py
