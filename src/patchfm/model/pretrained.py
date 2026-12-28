"""Released weights of the causal simulator (CausalSim), downloaded from the repo's GitHub releases.

    from patchfm.model.pretrained import pretrained
    model = pretrained("cs_v3g")          # downloaded once, then cached under torch.hub's directory

Each release asset is a run's final/causal_sim.pt as train_causal.py saves it (config, fp32 EMA weights, step), so
patchfm.model.causal.load reads a downloaded copy too, once it is renamed causal_sim.pt in a directory of its own. The
hash in each file name is the first 8 hex digits of the file's SHA-256, which torch.hub checks after downloading.
"""

from __future__ import annotations

import torch

from patchfm.model.causal import CausalSim

RELEASES = "https://github.com/smestern/patchfm/releases/download"

# name: (release tag, asset file name, SHA-256)
WEIGHTS = {
    # cs_v3e/final + 80k steps at 2e-5. The default: best on recorded steps (.85 vs .82), level on unseen cells.
    "cs_v3g": ("cs_v3g", "cs_v3g-f7f93b57.pt", "f7f93b57ce718328cca2da8ff438e86ede11af560a4f75ca77063850d02b5b2d"),
    # cs_v3d/final + 80k steps at 1e-4 on all eight dandisets.
    "cs_v3e": ("cs_v3e", "cs_v3e-6e5a7611.pt", "6e5a7611c28dbadee5f4393bc69bc517ddf84ea3561fbe8e31ba89d4220d97bc"),
}
DEFAULT = "cs_v3g"


def url(name: str = DEFAULT) -> str:
    tag, file_name, _ = WEIGHTS[name]
    return f"{RELEASES}/{tag}/{file_name}"


def pretrained(name: str = DEFAULT, device: str | torch.device = "cpu", model_dir: str | None = None) -> CausalSim:
    """The released CausalSim `name` (a key of WEIGHTS), in eval mode on `device`. The file is downloaded to
    model_dir (default: torch.hub's checkpoints directory) on first use and checked against its hash."""
    if name not in WEIGHTS:
        raise KeyError(f"no released weights named {name!r}; known: {', '.join(WEIGHTS)}")
    _, file_name, _ = WEIGHTS[name]
    st = torch.hub.load_state_dict_from_url(url(name), model_dir=model_dir, map_location=device, check_hash=True,
                                            file_name=file_name, weights_only=True)
    model = CausalSim(**st["config"]).to(device)
    model.load_state_dict(st["state_dict"])
    return model.eval()
