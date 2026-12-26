"""
Dataset utilities for cv-sbi-spin (SPIN).

Sim data: ReducedCVDataset — (theta_infer, x) pairs, legacy normalization.
Real data: RealBeatsDataset — unlabeled x tensors from per-patient H5 files.

Both datasets preload all data into RAM at init.
"""

import json
import os
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


PARAM_KEYS = [
    "AVD", "Bla", "Blv", "Bra", "Brv",
    "Cas", "Cvp", "Cvs", "Eap",
    "Eedref_la", "Eedref_lv", "Eedref_ra", "Eedref_rv",
    "Emax_LA", "Emax_LV", "Emax_RA", "Emax_RV",
    "HR", "Rap", "Ras", "Tmax", "Tmax_a",
    "Vs", "τ", "τ_a",
]

_HR_IDX        = PARAM_KEYS.index("HR")
PARAM_KEYS_INFER = [k for k in PARAM_KEYS if k != "HR"]  # 24-dim

WAVE_KEYS_REDUCED = ["Prv", "Pra", "Pvp", "Pap"]
N_REDUCED_CHANNELS = len(WAVE_KEYS_REDUCED)   # 4
N_SCALARS          = 5                         # MAP, SBP, DBP, SV, HR
T                  = 201
OBS_DIM            = N_REDUCED_CHANNELS * T + N_SCALARS  # 809


class ReducedCVDataset(Dataset):
    """
    Returns (theta_infer, x) where:
      theta_infer : (24,)  — all params except HR
      x           : (809,) — 4 z-scored waveforms (4*201) + 5 scalars
                             scalars: MAP, SBP, DBP (via z-scored Pas), SV (via Vlv std), HR_z

    All data preloaded into RAM at init. self.theta and self.x are accessible
    directly for theta stats collection etc.
    """

    def __init__(self, data_dir, index_entries, stats, log=print):
        w = stats["waves"]
        p = stats["parameters"]

        wave_mean = np.array([w[k]["mean"] for k in WAVE_KEYS_REDUCED], dtype=np.float32)[:, None]
        wave_std  = np.array([w[k]["std"]  for k in WAVE_KEYS_REDUCED], dtype=np.float32)[:, None] + 1e-8

        pas_mean = w["Pas"]["mean"];  pas_std = w["Pas"]["std"] + 1e-8
        vlv_std  = w["Vlv"]["std"] + 1e-8
        hr_mean  = p["HR"]["mean"];   hr_std  = p["HR"]["std"] + 1e-8

        n = len(index_entries)
        theta_buf = np.empty((n, len(PARAM_KEYS_INFER)), dtype=np.float32)
        x_buf     = np.empty((n, OBS_DIM),               dtype=np.float32)

        handles = {}
        log_interval = max(1, n // 20)
        for i, entry in enumerate(index_entries):
            path = os.path.join(data_dir, entry["file"])
            if path not in handles:
                handles[path] = h5py.File(path, "r")
            g = handles[path][entry["group"]]

            theta_raw = np.array([float(g[f"parameters/{k}"][()]) for k in PARAM_KEYS],
                                 dtype=np.float32)
            hr_raw = theta_raw[_HR_IDX]
            theta_buf[i] = np.concatenate([theta_raw[:_HR_IDX], theta_raw[_HR_IDX + 1:]])

            waves = np.stack([g[f"waves/{k}"][:] for k in WAVE_KEYS_REDUCED]).astype(np.float32)
            waves = (waves - wave_mean) / wave_std  # (4, 201)

            pas   = g["waves/Pas"][:].astype(np.float32)
            pas_z = (pas - pas_mean) / pas_std
            vlv   = g["waves/Vlv"][:].astype(np.float32)
            sv    = (vlv.max() - vlv.min()) / vlv_std
            hr_z  = (hr_raw - hr_mean) / hr_std

            x_buf[i, :N_REDUCED_CHANNELS * T] = waves.ravel()
            x_buf[i, N_REDUCED_CHANNELS * T:] = [pas_z.mean(), pas_z.max(), pas_z.min(), sv, hr_z]

            if (i + 1) % log_interval == 0 or i == n - 1:
                log(f"  sims {i + 1}/{n} ({100*(i+1)//n}%)")

        for fh in handles.values():
            fh.close()

        self.theta = torch.from_numpy(theta_buf)
        self.x     = torch.from_numpy(x_buf)

    def __len__(self):
        return len(self.theta)

    def __getitem__(self, idx):
        return self.theta[idx], self.x[idx]



class PreloadedCVDataset(Dataset):
    """ReducedCVDataset's tensors, read from a prebuilt cache instead of the HDF5 files.

    Same interface and same values -- verified against ReducedCVDataset on this manifest:
    theta is bit-identical and x agrees to 2.4e-7, which is float32 rounding from the
    +1e-8 this file adds to wave_std.

    Why it exists: ReducedCVDataset opens and seeks per item at ~200 sims/s, so a 3M set
    costs hours of wall clock in EVERY run that reads it, and it holds one open h5py
    handle per batch file -- 2985 of them for the 3M set, which overruns the default 1024
    file-descriptor limit outright.
    """

    def __init__(self, theta, x):
        self.theta, self.x = theta, x

    def __len__(self):
        return len(self.theta)

    def __getitem__(self, idx):
        return self.theta[idx], self.x[idx]


def load_tensor_cache(path, manifest, stats_path, n_sims, log=print):
    """Cache rows are in manifest order, so they slice exactly as manifest["index"] does.

    Refuses a cache built against a different manifest length or a different
    norm_stats.json: x is z-scored at extraction time, so a stats mismatch would silently
    train on differently normalised inputs.
    """
    import torch
    d = torch.load(path, weights_only=False, map_location="cpu")
    if d["n_sims"] != len(manifest["index"]):
        raise SystemExit(f"cache has {d['n_sims']} sims, manifest has "
                         f"{len(manifest['index'])} -- point --sim-data-root at the "
                         f"manifest the cache was built from, or rebuild the cache")
    if Path(d["stats_path"]).resolve() != Path(stats_path).resolve():
        raise SystemExit(f"cache was z-scored with {d['stats_path']} but this run uses "
                         f"{stats_path} -- rebuild the cache or pass the matching stats")
    theta = d["theta"][:n_sims].float()
    x = d["x"][:n_sims].float()
    log(f"  preload cache {path}: {d['n_sims']} sims available, using {len(theta)}; "
        f"theta {tuple(theta.shape)} x {tuple(x.shape)}")
    return PreloadedCVDataset(theta, x)


class RealBeatsDataset(Dataset):
    """
    Unlabeled real patient beats. Returns x tensors only (no theta).

    Each .h5 file = one patient; takes the first beat_* group.
    Same legacy normalization as ReducedCVDataset — shared sim-fitted affine map.
    All 802 beats preloaded into RAM at init (~2.5 MB).
    """

    def __init__(self, data_dir, stats, log=print):
        w = stats["waves"]
        p = stats["parameters"]

        wave_mean = np.array([w[k]["mean"] for k in WAVE_KEYS_REDUCED], dtype=np.float32)[:, None]
        wave_std  = np.array([w[k]["std"]  for k in WAVE_KEYS_REDUCED], dtype=np.float32)[:, None] + 1e-8

        pas_mean = w["Pas"]["mean"];  pas_std = w["Pas"]["std"] + 1e-8
        vlv_std  = w["Vlv"]["std"] + 1e-8
        hr_mean  = p["HR"]["mean"];   hr_std  = p["HR"]["std"] + 1e-8

        import pathlib
        files = sorted(str(fp) for fp in pathlib.Path(data_dir).glob("*.h5"))
        n = len(files)
        x_buf = np.empty((n, OBS_DIM), dtype=np.float32)

        for i, fpath in enumerate(files):
            with h5py.File(fpath, "r") as f:
                beat_keys = sorted(k for k in f.keys() if k.startswith("beat_"))
                g = f[beat_keys[0]]

                waves = np.stack([g[f"waves/{k}"][:] for k in WAVE_KEYS_REDUCED]).astype(np.float32)
                waves = (waves - wave_mean) / wave_std

                map_z = (float(g["summaries/map"][()]) - pas_mean) / pas_std
                sbp_z = (float(g["summaries/sbp"][()]) - pas_mean) / pas_std
                dbp_z = (float(g["summaries/dbp"][()]) - pas_mean) / pas_std
                sv_z  = float(g["summaries/sv"][()]) / vlv_std
                hr_z  = (float(g["parameters/HR"][()]) - hr_mean) / hr_std

                x_buf[i, :N_REDUCED_CHANNELS * T] = waves.ravel()
                x_buf[i, N_REDUCED_CHANNELS * T:] = [map_z, sbp_z, dbp_z, sv_z, hr_z]

        log(f"  loaded {n} real beats")
        self.x = torch.from_numpy(x_buf)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx]


def load_stats(stats_path="norm_stats.json"):
    if not os.path.exists(stats_path):
        raise FileNotFoundError(f"{stats_path} not found.")
    with open(stats_path) as f:
        return json.load(f)


def load_manifest(manifest_path):
    with open(manifest_path) as f:
        return json.load(f)
