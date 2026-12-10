"""
SPIN training: sim<->real dual generators + information-preserving posterior.

v3 (exp/dual-flow-anchor): two separate encoder+flow pairs instead of one shared
one.

  E_sim  + flow_sim  : trained on genuine x_sim (npe_sim, direct) AND on the
                       sim->real->sim round trip x_srs = G_rs(G_sr(x_sim))
                       (npe_srs), combined via lam_info -- same mechanism as
                       v2c, just relabeled now that there's a second pair.
                       Round-trip gradient reaches BOTH G_sr and G_rs (via the
                       generator step's attached x_srs, unchanged from v2c).
  E_real + flow_real : NEW. Trained ONLY on (G_sr(x_sim), theta_sim) pairs --
                       exact, ground-truth-labeled (G_sr operates sample-wise,
                       so there's no matching/pseudo-labeling problem the way
                       there is for real patient data in the JDOT line). This
                       gradient reaches G_sr only, not G_rs -- a direct, one-hop
                       task anchor for the sim->real generator specifically.
                       Mirrors the same attached-in-generator-step /
                       detached-in-its-own-posterior-step pattern already used
                       for E_sim/flow_sim's round-trip term.

cyc and id both stay L1 (no adversarial critic for either, for now) at v2c's
weights. D_R/D_S (WDGRL domain-realism critics) are unchanged from v2c.

v3/v3b had a high-frequency residual penalty (hf_sr/hf_rs, box-filter high-pass
via avg_pool1d) as a steganography guard on G_sr's direct anchor -- see
experiments.csv (v3 row) for the original motivation. v3c removes it entirely
(the --lam-hf/--hf-kernel mechanism no longer exists) and replaces it with
smoothness_penalty below, after a linear-probe test (results/cv-sbi-spin/
across_runs/stego_probe_summary.csv) showed decodable theta signal in G_sr's
residual concentrated about as much in the low-frequency band as the high --
hf_sr's fixed high-pass cutoff was fighting the wrong shape of constraint, and
a checkpoint with collapsed real-patient calibration (exp-v3rerun2_spin ep450)
showed its residual decoding theta *better* than the raw sim input itself
(R2=0.22 vs ceiling 0.18), spread across both bands.

v3c: smoothness_penalty (second-order curvature, mean(|delta[t+1] - 2*delta[t]
+ delta[t-1]|)) on G_sr's and G_rs's own residual, wave-only portion. Rationale
differs from hf_sr's G_sr-only anti-smuggling scope: a code needs many small,
independent oscillations to pack bits (high curvature by construction), while a
genuine physiological correction is smooth (low curvature) even at large
magnitude, so this penalizes wiggliness specifically without fighting legitimate
bulk shifts the way a magnitude penalty would -- and unlike hf_sr, there's no
frequency-band cutoff to be wrong about. Applied to BOTH generators (not just
G_sr) for an independent reason: real physiological waveforms are smooth, so a
wiggly translation is undesirable either direction regardless of smuggling risk
-- G_rs's earlier hf_rs exclusion was specifically about it having no anchor to
smuggle through, which doesn't apply to a general realism constraint. Weight
--lam-smooth=0.2 is a starting estimate (reasoned from hf_sr's historical
logged magnitude x weight, scaled up to cover both frequency bands instead of
just high), not empirically tuned -- watch smooth_sr/smooth_rs and L_id/L_real/
w1_R in the first epochs of a v3c run and adjust if it's clearly over/under-
constraining.

v3c also adds a live version of the stego probe (RidgeCV, G_sr's residual on
held-out val_ds -> theta) logged every --calib-every epochs alongside
calib_score, so decodability can be watched during training instead of only
inferred post-hoc from calibration collapse.

Note: this isn't the only steganography guard in the system -- --clamp-info-gap
(relu(npe_srs - npe_sim), gradient to G only when the round trip is *harder*
than a genuine sim, not just informative) already provides a related, weaker
check via the round-trip path. The two aren't redundant (clamp-info-gap can't
see the intermediate G_sr(x_sim) representation at all, only the round-tripped
endpoint after G_rs has had a chance to launder it -- see experiments.csv/the
session notes this design came out of) but both now sit in the system; noted,
not considered a problem.

v3b: exp-v3_spin trained cleanly through ~ep396 then diverged catastrophically
at ep397-399 (L_adv/L_cyc/L_id/hf_rs/w1_S all spiked to the millions), mostly
recovering by ep400. Diagnosis: npe_sim and npe_real (both independent of
G_rs) stayed completely normal throughout -- every exploding quantity passes
through G_rs regardless of input, pointing at G_rs's own weights becoming
numerically pathological, not a bad-input cascade from G_sr/E_real. Three
changes in response:

  1. Dropped hf_rs from the loss (still computed/logged, just not weighted
     in). Its original motivation -- guarding a direct task anchor against
     steganographic smuggling -- never applied to G_rs (which has no direct
     task anchor to smuggle through); it was applied there symmetrically
     rather than for a real reason, and is a plausible (unconfirmed)
     contributor to G_rs's instability. hf_sr is kept -- G_sr's anchor is
     real and the threat model still applies there.

  2. Mixup on the critic's real-batch sampling (--use-mixup, Beta(alpha,alpha)
     interpolation between random real-patient pairs) -- ported from
     cv-dann-sbi/train_joint.py's proven v3 recipe, never previously used in
     this project. Augments the small (802-patient) real-side critic data so
     D_R/D_S don't just memorize the exact patient set.

  3. (An earlier attempt at this v3b also added a scalar realignment step for
     E_real's input here -- that attempt was killed off and its outputs/
     results deleted. It was the leading suspect for why its canonical
     inference route (x_real -> G_sr -> E_real/flow_real) regressed sharply on
     Eap/Cas/Ras versus v3 despite Rap holding steady and coverage staying
     poor on both; see experiments.csv. This v3b does not include it --
     reverting isolates that variable before trying the decoupled gradient
     clipping below, rather than compounding changes the way v3 -> the earlier
     v3b attempt did.)

This v3b (rerun after the earlier attempt above): reverts the scalar
realignment described above and adds decoupled gradient clipping -- G_sr and
G_rs now get separate clip_grad_norm_ calls instead of one combined-norm call
over both. Motivation: v3's ep397-399 divergence traced specifically to
G_rs's own weights going numerically pathological while G_sr/E_sim/E_real
stayed normal throughout -- a combined clip rescales both generators'
gradients by the same factor when the combined norm exceeds the threshold, so
G_rs's exploding gradient was suppressing G_sr's own (unrelated, healthy)
gradient by the same amount rather than being isolated. Keeps the hf_rs drop
(never applied to G_rs's non-existent direct anchor to begin with) and the
D_R/D_S checkpointing fix below, both independently justified.

Also fixed: D_R/D_S were never saved in checkpoints (only encoder_sim/flow_sim/
encoder_real/flow_real/G_sr/G_rs) -- --resume would have restarted the critics
from scratch while generators resumed already-trained, giving generators a
free adversarial pass until critics relearned. Now saved/loaded like everything
else; --resume falls back to scratch-critics with a warning if an older
checkpoint predates this fix.

Schedule (per v2c):
  Phase 0  flow-warmup   (ep 1-2)    E_sim/flow_sim's flow trains, encoder frozen
  Phase 1  enc-warmup    (ep 3-12)   E_sim trains, flow_sim frozen
  Phase 2  joint         (ep 13+)    per-batch: critic loop -> generator step ->
                                      sim posterior step -> real posterior step

E_real/flow_real only train in the joint phase (their only input, G_sr(x_sim),
doesn't exist as a meaningful signal before G_sr itself starts training there).

Per-batch step order (joint phase only):
  1. Critic inner loop   - n_critic updates to D_R, D_S (WGAN-GP; G outputs detached)
  2. Generator step      - update G_sr, G_rs; L_adv + L_cyc + L_id + L_info
                            + lam_real*L_real_anchor + lam_smooth*(smooth_sr + smooth_rs)
  3. Sim posterior step  - update E_sim, flow_sim (x_srs detached, no grad into G)
  4. Real posterior step - update E_real, flow_real (G_sr(x_s) detached, no grad into G)

All optimizer steps clip gradients to max_norm=1.0 (matching v2c/cv-dann-sbi).

Optimizers:
  opt_critic : Adam(D_R + D_S,           lr=1e-4, betas=(0.5, 0.9))
  opt_G      : Adam(G_sr + G_rs,         lr=1e-4, betas=(0.5, 0.999))
  opt_sim    : AdamW(E_sim + flow_sim,   lr=1e-4)
  opt_real   : AdamW(E_real + flow_real, lr=1e-4)

See experiments.csv for run-by-run rationale and results.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler, Subset
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

sys.path.insert(0, str(Path(__file__).parent))
from dataset import (
    ReducedCVDataset, RealBeatsDataset,
    load_stats, load_manifest,
    PARAM_KEYS_INFER, N_REDUCED_CHANNELS, N_SCALARS, T,
)

_WAVE_DIM = N_REDUCED_CHANNELS * T  # 804
_PROBE_KERNEL = 5  # low/high-freq split kernel for the live stego probe, matches
                   # eval_stego_probe_v3.py's _HF_KERNEL for direct comparability
from models import (
    LipschitzEncoder, build_flow_net, MLPPosteriorHead,
    DualBranchGenerator, DualBranchDiscriminator,
)


# ── Losses ────────────────────────────────────────────────────────────────────

def gradient_penalty(disc_fn, x_fake, x_real, device):
    """
    1-Lipschitz gradient penalty for WGAN-GP at random interpolates between a
    (detached) fake and real batch. disc_fn already handles wave_only slicing.
    """
    eps   = torch.rand(x_fake.shape[0], 1, device=device)
    x_hat = (eps * x_fake.detach() + (1 - eps) * x_real.detach()).requires_grad_(True)
    f_hat = disc_fn(x_hat)
    grads = torch.autograd.grad(f_hat.sum(), x_hat, create_graph=True)[0]
    return ((grads.norm(2, dim=1) - 1) ** 2).mean()


def mixup_real(real_beats: torch.Tensor, n: int, alpha: float, device) -> torch.Tensor:
    """
    Beta(alpha,alpha)-interpolated pairs of real patients -- augments the
    critic's real-side training data so it doesn't just memorize the (small,
    802-patient) real set. Ported from cv-dann-sbi/train_joint.py's proven v3
    recipe; never previously used in this project (v3b).
    """
    idx_i = torch.randint(0, len(real_beats), (n,), device=device)
    idx_j = torch.randint(0, len(real_beats), (n,), device=device)
    lam   = torch.distributions.Beta(alpha, alpha).sample((n,)).to(device).unsqueeze(1)
    return lam * real_beats[idx_i] + (1 - lam) * real_beats[idx_j]


def smoothness_penalty(delta_wave: torch.Tensor) -> torch.Tensor:
    """
    delta_wave: (B, N_REDUCED_CHANNELS, T) -- a generator's own residual
    (x_out - x_in), wave portion only.

    Second-order (curvature) roughness: mean(|delta[t+1] - 2*delta[t] +
    delta[t-1]|), penalizing local sign-changes in slope (oscillation) rather
    than magnitude or a fixed frequency-band cutoff. See module docstring for
    why this targets steganographic smuggling without hf_sr/hf_rs's blind spot
    (decodable signal found in both frequency bands, not just high), and why
    it's applied to both generators unlike hf_sr's G_sr-only scope.
    """
    d2 = delta_wave[:, :, 2:] - 2 * delta_wave[:, :, 1:-1] + delta_wave[:, :, :-2]
    return d2.abs().mean()


def loss_generator(G_sr, G_rs, D_R, D_S, E_sim, flow_sim, E_real, flow_real,
                   x_s, x_r, theta, lam_cyc, lam_id, lam_info, lam_adv, lam_real, lam_smooth,
                   wave_only=False, clamp_info_gap=False):
    """
    Generator step: update G_sr and G_rs.

    E_sim/flow_sim and E_real/flow_real are used as fixed functions here --
    gradients flow THROUGH them back to G_sr/G_rs (no .detach()), but their
    weights are not in opt_G so they don't update here (only via opt_sim/
    opt_real in the posterior steps). D_R/D_S are likewise fixed here.

    wave_only: generators receive/return waves only (804-dim); scalars are passed
               through unchanged and concatenated back before encoder/discriminator calls.
    clamp_info_gap: L_info = relu(npe_srs - npe_sim) instead of npe_srs -- gradient to
                    generator only when translated reals are harder than pure sims.
                    Applies to the E_sim round-trip term only (npe_srs); the new
                    E_real anchor (L_real) is unclamped -- see module docstring.

    L_G = lam_adv*L_adv + lam_cyc*L_cyc + lam_id*L_id + lam_info*L_info
        + lam_real*L_real + lam_smooth*(smooth_sr + smooth_rs)
    """
    def _gen(G, x):
        """Apply generator, routing scalars around it when wave_only."""
        if wave_only:
            waves_out = G(x[:, :_WAVE_DIM])
            return torch.cat([waves_out, x[:, _WAVE_DIM:]], dim=1)
        return G(x)

    def _disc(D, x):
        """Call discriminator on waves only when wave_only."""
        return D(x[:, :_WAVE_DIM]) if wave_only else D(x)

    # Forward passes
    x_sr  = _gen(G_sr, x_s)   # sim -> real
    x_rs  = _gen(G_rs, x_r)   # real -> sim
    x_srs = _gen(G_rs, x_sr)  # sim -> real -> sim  (round trip)
    x_rsr = _gen(G_sr, x_rs)  # real -> sim -> real (round trip)

    # WDGRL adversarial term (unchanged from v2c) -- generators push critics'
    # score on the translated (fake) side up; D_R/D_S are frozen here (not in
    # opt_G), trained separately in their own multi-step critic loop.
    L_adv = -_disc(D_R, x_sr).mean() - _disc(D_S, x_rs).mean()

    # Cycle consistency -- L1 on both round trips (unchanged, kept L1 deliberately:
    # this is G_rs's only remaining consistency check now that it doesn't get a
    # direct task anchor, and a distributional/adversarial cyc loss would only
    # guarantee aggregate shape match, not per-sample self-recovery)
    L_cyc = (x_srs - x_s).abs().mean() + (x_rsr - x_r).abs().mean()

    # Identity -- L1, no adversarial critic for now (unchanged from v2c)
    L_id = (_gen(G_rs, x_s) - x_s).abs().mean() + (_gen(G_sr, x_r) - x_r).abs().mean()

    # Round-trip information preservation (E_sim/flow_sim) -- sim->real->sim only,
    # no .detach() on E_sim/flow_sim (gradient reaches G_sr AND G_rs, since x_srs
    # is a function of both)
    if lam_info > 0:
        npe_srs = -flow_sim.log_prob(theta, condition=E_sim(x_srs)).mean()
        if clamp_info_gap:
            with torch.no_grad():
                npe_sim_ref = -flow_sim.log_prob(theta, condition=E_sim(x_s)).mean()
            L_info = torch.relu(npe_srs - npe_sim_ref)
        else:
            L_info = npe_srs
    else:
        L_info = torch.zeros(1, device=x_s.device).squeeze()

    # Direct real-side anchor (E_real/flow_real) -- gradient reaches G_sr
    # only (x_rs/G_rs never appear in this term at all)
    if lam_real > 0:
        L_real = -flow_real.log_prob(theta, condition=E_real(x_sr)).mean()
    else:
        L_real = torch.zeros(1, device=x_s.device).squeeze()

    # Smoothness (curvature) penalty -- both generators, see module docstring for
    # why this replaces hf_sr/hf_rs and why it applies to G_rs too (unlike hf_rs).
    if lam_smooth > 0:
        delta_sr_wave = (x_sr - x_s)[:, :_WAVE_DIM].view(-1, N_REDUCED_CHANNELS, T)
        delta_rs_wave = (x_rs - x_r)[:, :_WAVE_DIM].view(-1, N_REDUCED_CHANNELS, T)
        smooth_sr = smoothness_penalty(delta_sr_wave)
        smooth_rs = smoothness_penalty(delta_rs_wave)
    else:
        smooth_sr = torch.zeros(1, device=x_s.device).squeeze()
        smooth_rs = torch.zeros(1, device=x_s.device).squeeze()

    loss = (lam_adv * L_adv + lam_cyc * L_cyc + lam_id * L_id + lam_info * L_info
            + lam_real * L_real + lam_smooth * (smooth_sr + smooth_rs))

    with torch.no_grad():
        delta   = (x_sr - x_s).abs()
        delta_w = delta[:, :_WAVE_DIM].mean().item()
        delta_s = delta[:, _WAVE_DIM:].mean().item()

    return loss, {
        "adv":       L_adv.item(),
        "cyc":       L_cyc.item(),
        "id":        L_id.item(),
        "info":      L_info.item(),
        "real":      L_real.item(),
        "smooth_sr": smooth_sr.item(),
        "smooth_rs": smooth_rs.item(),
        "delta_w":   delta_w,
        "delta_s":   delta_s,
    }


def loss_critics(G_sr, G_rs, D_R, D_S, x_s, x_r, gp_weight, device, wave_only=False):
    """
    Critic step: update D_R and D_S as genuine WGAN-GP critics -- one call
    per n_critic inner iteration. Unchanged from v2c.

    L_critic = -(E[D(real)] - E[D(fake)]) + gp_weight * GP   (per critic, summed)
    """
    def _gen(G, x):
        if wave_only:
            return torch.cat([G(x[:, :_WAVE_DIM]), x[:, _WAVE_DIM:]], dim=1)
        return G(x)

    def _disc_R(x): return D_R(x[:, :_WAVE_DIM]) if wave_only else D_R(x)
    def _disc_S(x): return D_S(x[:, :_WAVE_DIM]) if wave_only else D_S(x)

    x_sr = _gen(G_sr, x_s).detach()
    x_rs = _gen(G_rs, x_r).detach()

    w1_R = _disc_R(x_r).mean() - _disc_R(x_sr).mean()
    w1_S = _disc_S(x_s).mean() - _disc_S(x_rs).mean()

    gp_R = gradient_penalty(_disc_R, x_sr, x_r, device)
    gp_S = gradient_penalty(_disc_S, x_rs, x_s, device)

    loss = (-w1_R + gp_weight * gp_R) + (-w1_S + gp_weight * gp_S)
    return loss, {"w1_R": w1_R.item(), "w1_S": w1_S.item(),
                 "gp_R": gp_R.item(), "gp_S": gp_S.item()}


def loss_sim_posterior(E_sim, flow_sim, x_s, theta, x_srs_detached, lam_info):
    """
    Sim posterior step: update E_sim and flow_sim.
    x_srs_detached must already be detached -- no grad flows into G from this step.

    L = -log flow_sim(theta | E_sim(x_s)) + lam_info * (-log flow_sim(theta | E_sim(x_srs_detached)))
    """
    npe_sim = -flow_sim.log_prob(theta, condition=E_sim(x_s)).mean()

    if x_srs_detached is not None and lam_info > 0:
        npe_srs = -flow_sim.log_prob(theta, condition=E_sim(x_srs_detached)).mean()
    else:
        npe_srs = torch.zeros(1, device=x_s.device).squeeze()

    loss = npe_sim + lam_info * npe_srs
    return loss, {"npe_sim": npe_sim.item(), "npe_srs": npe_srs.item()}


def loss_real_posterior(E_real, flow_real, x_sr_detached, theta, z_noise_sigma=0.0):
    """
    Real posterior step: update E_real and flow_real.
    x_sr_detached (= G_sr(x_s), detached) must already be detached -- no grad
    flows into G_sr from this step. theta is theta_sim -- (G_sr(x_sim), theta_sim)
    is an exact pair, no matching/pseudo-labeling needed (unlike the JDOT line's
    real patient data, which has no known sim correspondence at all).

    z_noise_sigma (v3e): isotropic Gaussian noise added to E_real's output before
    it conditions flow_real, targeting a specific failure mode diagnosed across
    v3/v3b/v3rerun2/v3rerun3/v3c (see experiments.csv): flow_real's posterior
    sharpens as npe_real improves with training, and even a small, roughly-constant
    gap between E_real(G_sr(sim)) (what flow_real trains on) and E_real(G_sr(real))
    (what it's evaluated on at inference) becomes increasingly punishing as the
    flow's tolerance around each training point shrinks -- the gap itself doesn't
    need to grow for calibration to collapse, confirmed via a direct MMD2 probe
    across checkpoints (results/cv-sbi-spin/across_runs/latent_gap_summary.csv)
    that ran opposite a naive "bigger gap causes worse calibration" story. Training
    flow_real to stay accurate under small perturbations of its own conditioning
    vector directly counters this: it can no longer collapse into an arbitrarily
    narrow peak around exact training points. sigma is data-grounded, not guessed --
    measured directly as the isotropic-equivalent per-dimension gap between
    E_real(G_sr(held-out sims)) and E_real(G_sr(802 real patients)) on the
    checkpoint this change is built on top of (exp-v3d_spin ep380: centroid
    distance 1.031 over 128 dims -> 0.091 per-dim).

    L = -log flow_real(theta | E_real(x_sr_detached) + noise)
    """
    z = E_real(x_sr_detached)
    if z_noise_sigma > 0:
        z = z + torch.randn_like(z) * z_noise_sigma
    npe_real = -flow_real.log_prob(theta, condition=z).mean()
    return npe_real, {"npe_real": npe_real.item()}


# ── Helpers ───────────────────────────────────────────────────────────────────

def lambda_info_schedule(epoch, joint_start, joint_end, ramp_epochs=50):
    """Linear ramp from 0 → 1 over first ramp_epochs of joint phase."""
    joint_ep = epoch - joint_start
    return min(1.0, joint_ep / ramp_epochs)


def make_log(run_dir: Path):
    run_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = run_dir / f"train_{ts}.log"
    fh = open(log_path, "w")

    def log(msg):
        print(msg, flush=True)
        fh.write(msg + "\n")
        fh.flush()

    return log, fh


def save_checkpoint(ckpt_dir: Path, E_sim, flow_sim, E_real, flow_real, G_sr, G_rs, D_R, D_S):
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(E_sim.state_dict(),    ckpt_dir / "encoder_sim.pt")
    torch.save(flow_sim,              ckpt_dir / "flow_sim.pt")
    torch.save(E_real.state_dict(),   ckpt_dir / "encoder_real.pt")
    torch.save(flow_real,             ckpt_dir / "flow_real.pt")
    torch.save(G_sr.state_dict(),     ckpt_dir / "G_sr.pt")
    torch.save(G_rs.state_dict(),     ckpt_dir / "G_rs.pt")
    torch.save(D_R.state_dict(),      ckpt_dir / "D_R.pt")
    torch.save(D_S.state_dict(),      ckpt_dir / "D_S.pt")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run",          required=True)
    parser.add_argument("--version",      default="1")
    parser.add_argument("--sim-data-root", required=True)
    parser.add_argument("--real-data",    required=True)
    parser.add_argument("--n-sims",       type=int, required=True)
    parser.add_argument("--n-val-sims",   type=int, default=2000,
                        help="Held-out sims (from manifest_test.json, never trained on) used "
                             "each epoch for a validation npe_real reading -- one extra no_grad "
                             "batch/epoch, negligible cost vs the ~n_sims/batch_size training "
                             "batches already run. Set 0 to disable.")
    parser.add_argument("--ckpt-every",   type=int, default=0, metavar="N",
                        help="Unconditionally snapshot every N joint epochs to "
                             "checkpoints/<ts>_ep<N>/. The --calib-threshold snapshots "
                             "are conditional on calib_score clearing the threshold, so "
                             "a long run can go hundreds of epochs with nothing saved "
                             "(exp-v3d went quiet after ep190 of 400); this guarantees a "
                             "usable mid-run checkpoint. 0 = off.")
    parser.add_argument("--calib-every",  type=int, default=10,
                        help="Compute real-patient Rap/Ras 90%% credible-interval coverage every N "
                             "joint epochs and checkpoint on it (harmonic mean of closeness-to-"
                             "nominal-0.90 for each). Rap/Ras have directly-measured ground truth "
                             "(PVR/SVR) on real patients, unlike Cas/Eap -- so unlike npe_real_val "
                             "(a sim-side proxy via G_sr(x_sim)), this measures calibration on the "
                             "actual target population. Expensive (802 patients x "
                             "--calib-n-samples flow samples each), hence not every epoch.")
    parser.add_argument("--calib-n-samples", type=int, default=300,
                        help="Posterior samples per real patient for the calibration checkpoint metric")
    parser.add_argument("--calib-threshold", type=float, default=0.7,
                        help="Save a checkpoint (accumulating, tagged by epoch -- NOT overwritten "
                             "in place, unlike the old single running-best pattern) every time "
                             "calib_score exceeds this. Rationale: calib_score alone rewards being "
                             "appropriately uncertain, not being accurate (an early, unconverged "
                             "checkpoint can score very well on coverage while its point estimates "
                             "are still poor -- confirmed on exp-v3rerun3_spin's ep50 checkpoint, "
                             "R2 collapsed even though calib_score=0.88 was its run's peak). "
                             "Checkpointing every high-calibration epoch instead of just the single "
                             "best lets a post-hoc scan pick whichever also has good npe_real, "
                             "rather than trusting calib_score's argmax blindly.")
    parser.add_argument("--real-held-out-frac", type=float, default=0.0,
                        help="v3d-split: fraction of the 802 real patients held out ENTIRELY -- "
                             "never touched during training in any form (not just excluded from "
                             "calib_score's ground truth, excluded from D_R/D_S critic sampling, "
                             "L_id, L_cyc, and mixup too). Addresses a real gap: every real patient "
                             "is already 'seen' unsupervised during training even though Rap/Ras "
                             "ground truth is never a training target, so calib_score (computed on "
                             "all 802) could soft-leak through that channel the way npe_real_val's "
                             "genuinely untouched held-out sims never could. calib_score/checkpoint "
                             "selection now computed ONLY on the train subset; the held-out subset's "
                             "patient filenames are written to run_info.json so eval scripts can "
                             "later score checkpoints on a population the model never touched at "
                             "all. Default 0.0 (off) for backward compatibility -- all runs through "
                             "v3h used the full 802.")
    parser.add_argument("--real-held-out-seed", type=int, default=42,
                        help="Seed for the train/held-out real-patient split (--real-held-out-frac).")
    parser.add_argument("--max-epochs",   type=int, default=400)
    parser.add_argument("--flow-warmup",  type=int, default=2)
    parser.add_argument("--enc-warmup",   type=int, default=10)
    parser.add_argument("--lam-cyc",      type=float, default=2.0)
    parser.add_argument("--lam-id",       type=float, default=1.0)
    parser.add_argument("--lam-info-max", type=float, default=1.0)
    parser.add_argument("--info-ramp",    type=int,   default=50,
                        help="Joint epochs over which lambda_info ramps 0→lam_info_max")
    parser.add_argument("--lam-real-max", type=float, default=1.0,
                        help="Target weight (ramped) on E_real/flow_real's direct task "
                             "anchor for G_sr -- new in v3")
    parser.add_argument("--real-ramp",    type=int,   default=50,
                        help="Joint epochs over which lam_real ramps 0→lam_real_max "
                             "(mirrors --info-ramp)")
    parser.add_argument("--lam-smooth",   type=float, default=0.2,
                        help="Weight on the smoothness (curvature) penalty (v3c, replaces "
                             "v3/v3b's hf_sr/hf_rs). Applied to BOTH G_sr and G_rs residuals. "
                             "Constant, not ramped -- a standing structural guard, not a "
                             "task-relevant term that should fade in importance over training. "
                             "0.2 is a starting estimate, not empirically tuned -- see module "
                             "docstring.")
    parser.add_argument("--posterior-model", choices=["flow", "mlp"], default="flow",
                        help="v4: 'mlp' replaces BOTH flow_sim and flow_real with "
                             "MLPPosteriorHead (point prediction + dropout-only uncertainty, "
                             "capacity-matched to the MAF5 flow it replaces -- see models.py). "
                             "Isolates how much of SPIN's calibration comes from the flow's "
                             "full-density modeling vs. the domain-translation architecture "
                             "itself. --flow-dropout is ignored in this mode; use "
                             "--mlp-dropout instead. Default 'flow' (unchanged behavior).")
    parser.add_argument("--mlp-dropout", type=float, default=0.1,
                        help="v4: dropout rate for MLPPosteriorHead (both flow_sim and "
                             "flow_real replacements), only used when --posterior-model mlp. "
                             "Default 0.1, reused from --flow-dropout's validated value (v3f "
                             "confirmed 0.1 works well; v3g's 0.2 over-regularized).")
    parser.add_argument("--flow-dropout", type=float, default=0.0,
                        help="v3f: dropout_probability inside flow_real's MADE/conditioner "
                             "blocks (nflows' build_maf, forwarded via sbi's posterior_nn). "
                             "Applied ONLY to flow_real, not flow_sim -- flow_sim isn't "
                             "diagnosed with the overconfidence problem this targets "
                             "(npe_real_val tracks npe_sim closely with no train/val gap, see "
                             "experiments.csv). Standard training-time regularization, not "
                             "MC-dropout -- doesn't itself widen the reported posterior at "
                             "inference (dropout is off for the deterministic eval-time pass), "
                             "it's a bet that a more robustly-trained conditioner generalizes "
                             "better to real patients' z's. Default 0.0 (off).")
    parser.add_argument("--drop-finest-skip", action="store_true",
                        help="v3h: drop the enc1->mix1 skip connection in both G_sr and G_rs "
                             "(DualBranchGenerator). enc1 is at full input resolution -- zero "
                             "bottleneck compression -- the highest-bandwidth pass-through in "
                             "the UNet and most plausible channel for near-identity fine-detail "
                             "leakage/smuggling. Complements --lam-smooth rather than replacing "
                             "it -- see models.py's DualBranchGenerator docstring.")
    parser.add_argument("--z-noise-sigma", type=float, default=0.0,
                        help="v3e: isotropic Gaussian noise added to E_real's output before it "
                             "conditions flow_real during the real posterior step. Counters flow "
                             "overconfidence by preventing the posterior from collapsing into an "
                             "arbitrarily narrow peak around exact training points -- see "
                             "loss_real_posterior's docstring. Data-grounded starting value: 0.09, "
                             "measured as the isotropic per-dim E_real(G_sr(sim)) vs "
                             "E_real(G_sr(real)) gap on exp-v3d_spin's ep380 checkpoint. Default 0 "
                             "(off) for backward compatibility with pre-v3e runs.")
    parser.add_argument("--freeze-scalars",  action="store_true",
                        help="Wave-only generators/discriminators; scalars bypass G and route directly to encoder")
    parser.add_argument("--no-sv", action="store_true",
                        help="Drop SV from the scalar tail entirely (4 scalars instead of 5) for both "
                             "E_sim and E_real -- ported from cv-dann-sbi/train_joint.py's --no-sv. SV "
                             "ground truth stays available separately (ReducedCVDataset.sv / "
                             "RealBeatsDataset.sv) for the reconstruct-and-recover-SV ablation even "
                             "though the model never sees it as input.")
    parser.add_argument("--clamp-info-gap", action="store_true",
                        help="L_info_G = relu(npe_srs - npe_sim): gradient to G only when gap > 0. "
                             "Applies to the E_sim round-trip term only, not the E_real anchor.")
    parser.add_argument("--no-info-in-G", action="store_true",
                        help="Zero lam_info in generator step; posterior still uses full ramp")
    parser.add_argument("--n-critic",     type=int,   default=5,
                        help="WDGRL: critic inner-loop updates per generator step")
    parser.add_argument("--gp-weight",    type=float, default=10.0,
                        help="WDGRL: gradient penalty weight (WGAN-GP Lipschitz constraint)")
    parser.add_argument("--lam-adv-max",  type=float, default=0.2,
                        help="WDGRL: target weight on the generator's adversarial term (ramped)")
    parser.add_argument("--adv-ramp",     type=int,   default=50,
                        help="Joint epochs over which lam_adv ramps 0→lam_adv_max")
    parser.add_argument("--use-mixup",    action="store_true",
                        help="v3b: Beta(alpha,alpha)-interpolate real patient pairs for the "
                             "critic's real-batch sampling, instead of raw draws -- ported from "
                             "cv-dann-sbi/train_joint.py's proven v3 recipe")
    parser.add_argument("--mixup-alpha",  type=float, default=0.2,
                        help="Beta distribution concentration for --use-mixup")
    parser.add_argument("--batch-size",   type=int, default=512)
    parser.add_argument("--lr-npe",       type=float, default=1e-4)
    parser.add_argument("--lr-gan",       type=float, default=1e-4)
    parser.add_argument("--latent-dim",   type=int, default=128)
    parser.add_argument("--stats-path",   default="norm_stats.json")
    parser.add_argument("--resume",       action="store_true",
                        help="Load existing checkpoints from run_dir and continue training")
    parser.add_argument("--start-epoch",  type=int, default=1,
                        help="Epoch offset for display and lambda schedule (set to prev max_epochs+1 when resuming)")
    parser.add_argument("--outputs-root", default="/home/sa4604/outputs/cv-sbi-spin",
                        help="Absolute root for run_dir")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = Path(args.outputs_root) / args.run
    log, log_fh = make_log(run_dir)

    ts = f"{datetime.now():%Y%m%d-%H%M%S}"
    log(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] Run: {args.run}  v={args.version}")
    log(f"Device: {device}  max_epochs: {args.max_epochs}")

    import subprocess
    try:
        git_hash = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                           text=True, stderr=subprocess.DEVNULL).strip()
    except subprocess.CalledProcessError:
        git_hash = "unknown"

    with open(run_dir / f"run_info_v{args.version}_{ts}.json", "w") as f:
        json.dump({
            "run": args.run, "version": args.version,
            "status": "running",
            "started": ts,
            "command": " ".join(["train_spin.py"] + sys.argv[1:]),
            "git_hash": git_hash,
        }, f, indent=2)

    flow_end  = args.flow_warmup
    enc_end   = flow_end + args.enc_warmup
    joint_start = enc_end + 1
    log(f"Phase boundaries — flow_end={flow_end}  enc_end={enc_end}  joint_start={joint_start}")

    # ── Data ──────────────────────────────────────────────────────────────────
    stats    = load_stats(args.stats_path)
    sim_root = Path(args.sim_data_root)
    manifest = load_manifest(sim_root / "manifest_train.json")

    include_sv = not args.no_sv
    n_scalars  = 4 if args.no_sv else N_SCALARS
    log(f"--no-sv={args.no_sv}  (n_scalars={n_scalars} for E_sim/E_real)")

    log(f"Loading {args.n_sims} sim observations...")
    sim_ds = ReducedCVDataset(str(sim_root / "train"), manifest["index"][:args.n_sims], stats,
                              log=log, include_sv=include_sv)
    sim_dl = DataLoader(sim_ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=0, pin_memory=True, drop_last=True)

    log(f"Loading real patient beats from {args.real_data}...")
    real_ds = RealBeatsDataset(args.real_data, stats, log=log, include_sv=include_sv)

    n_real = len(real_ds)
    if args.real_held_out_frac > 0:
        rng = np.random.RandomState(args.real_held_out_seed)
        perm = rng.permutation(n_real)
        n_heldout = int(round(n_real * args.real_held_out_frac))
        heldout_idx = np.sort(perm[:n_heldout])
        train_idx   = np.sort(perm[n_heldout:])
        heldout_files = [real_ds.file[i] for i in heldout_idx]
        log(f"Real patients: {len(train_idx)} train / {len(heldout_idx)} held-out "
            f"(frac={args.real_held_out_frac}, seed={args.real_held_out_seed}) -- "
            f"held-out patients never touched during training in any form")
    else:
        train_idx = np.arange(n_real)
        heldout_files = []

    real_ds_train = Subset(real_ds, train_idx.tolist())
    real_sampler = RandomSampler(real_ds_train, replacement=True, num_samples=len(sim_ds))
    real_dl = DataLoader(real_ds_train, batch_size=args.batch_size, sampler=real_sampler,
                         num_workers=0, pin_memory=True, drop_last=True)

    rap_idx = PARAM_KEYS_INFER.index("Rap")
    ras_idx = PARAM_KEYS_INFER.index("Ras")
    # Restricted to the train subset -- calib_score/checkpoint selection must never
    # see held-out patients, same rationale as the held-out split itself.
    real_gt_rap = real_ds.gt_rap[train_idx]  # physical units, directly measured (PVR)
    real_gt_ras = real_ds.gt_ras[train_idx]  # physical units, directly measured (SVR)
    rap_valid = ~np.isnan(real_gt_rap) & (real_gt_rap >= 0)
    ras_valid = ~np.isnan(real_gt_ras) & (real_gt_ras >= 0)

    val_ds = None
    if args.n_val_sims > 0:
        manifest_test = load_manifest(sim_root / "manifest_test.json")
        log(f"Loading {args.n_val_sims} held-out validation sims (manifest_test.json, "
            f"never trained on)...")
        val_ds = ReducedCVDataset(str(sim_root / "test"), manifest_test["index"][:args.n_val_sims],
                                  stats, log=log, include_sv=include_sv)
    log(f"Real beats: {len(train_idx)} train (of {len(real_ds)} total)  "
        f"(oversampled to ~{len(sim_ds)} per epoch)")
    real_train_x = real_ds.x[train_idx]
    real_beats_gpu = real_train_x.to(device)  # small; kept resident for mixup_real -- train subset only

    log("Collecting theta stats for flow...")
    theta_all = sim_ds.theta[:min(10_000, len(sim_ds))]

    # ── Models ────────────────────────────────────────────────────────────────
    E_sim  = LipschitzEncoder(latent_dim=args.latent_dim, n_scalars=n_scalars).to(device)
    E_real = LipschitzEncoder(latent_dim=args.latent_dim, n_scalars=n_scalars).to(device)
    if args.posterior_model == "mlp":
        # v4: point-prediction MLP+dropout replacing the flow on both sides, to
        # isolate how much of SPIN's real-patient calibration comes from the
        # flow's full-density modeling vs. the domain-translation architecture
        # itself -- see models.py's MLPPosteriorHead docstring.
        flow_sim  = MLPPosteriorHead(args.latent_dim, theta_all, dropout=args.mlp_dropout).to(device)
        flow_real = MLPPosteriorHead(args.latent_dim, theta_all, dropout=args.mlp_dropout).to(device)
        if abs(args.lam_real_max - 1.0) < 1e-9:
            log("WARNING: --posterior-model mlp with --lam-real-max at its old flow-era "
                "default (1.0). The MLP's MSE-based L_real is ~20-40x smaller in typical "
                "magnitude than the flow's unclamped NLL was (see experiments.csv, v4 row) "
                "-- L_real will be far less dominant in the generator's total loss than in "
                "any prior run unless --lam-real-max is raised to compensate (reasoned "
                "estimate: ~30). Proceeding as configured, but this is very likely not what "
                "you want.")
    else:
        flow_sim  = build_flow_net(args.latent_dim, theta_all).to(device)
        flow_real = build_flow_net(args.latent_dim, theta_all,
                                   dropout_probability=args.flow_dropout).to(device)
    G_sr    = DualBranchGenerator(wave_only=args.freeze_scalars,
                                  drop_finest_skip=args.drop_finest_skip).to(device)
    G_rs    = DualBranchGenerator(wave_only=args.freeze_scalars,
                                  drop_finest_skip=args.drop_finest_skip).to(device)
    D_R     = DualBranchDiscriminator(wave_only=args.freeze_scalars).to(device)
    D_S     = DualBranchDiscriminator(wave_only=args.freeze_scalars).to(device)

    if args.resume:
        ckpt_root = run_dir / "checkpoints"
        existing_ckpts = sorted(p for p in ckpt_root.glob("*") if p.is_dir())
        if not existing_ckpts:
            raise FileNotFoundError(f"--resume set but no checkpoint subfolders found in {ckpt_root}")
        resume_dir = existing_ckpts[-1]
        E_sim.load_state_dict(torch.load(resume_dir / "encoder_sim.pt", map_location=device, weights_only=True))
        flow_sim  = torch.load(resume_dir / "flow_sim.pt", map_location=device, weights_only=False)
        E_real.load_state_dict(torch.load(resume_dir / "encoder_real.pt", map_location=device, weights_only=True))
        flow_real = torch.load(resume_dir / "flow_real.pt", map_location=device, weights_only=False)
        G_sr.load_state_dict(torch.load(resume_dir / "G_sr.pt", map_location=device, weights_only=True))
        G_rs.load_state_dict(torch.load(resume_dir / "G_rs.pt", map_location=device, weights_only=True))
        if (resume_dir / "D_R.pt").exists():
            D_R.load_state_dict(torch.load(resume_dir / "D_R.pt", map_location=device, weights_only=True))
            D_S.load_state_dict(torch.load(resume_dir / "D_S.pt", map_location=device, weights_only=True))
            log(f"Resumed from checkpoints in {resume_dir} (including D_R/D_S)")
        else:
            log(f"Resumed from checkpoints in {resume_dir} -- D_R/D_S NOT found (checkpoint predates "
                f"critic saving), starting critics from scratch. Expect a rocky adjustment period "
                f"while they relearn against already-trained generators.")

    log(f"E_sim/E_real params: {sum(p.numel() for p in E_sim.parameters()):,} each")
    log(f"G_sr/G_rs params:  {sum(p.numel() for p in G_sr.parameters()):,} each")
    log(f"D_R/D_S params:    {sum(p.numel() for p in D_R.parameters()):,} each  (WDGRL critics)")
    log(f"WDGRL: n_critic={args.n_critic}  gp_weight={args.gp_weight}  "
        f"lam_adv_max={args.lam_adv_max} (ramped over {args.adv_ramp} joint epochs)  "
        f"grad_clip_norm=1.0")
    log(f"E_real anchor: lam_real_max={args.lam_real_max}  real_ramp={args.real_ramp}")
    log(f"Smoothness penalty (both generators, v3c): lam_smooth={args.lam_smooth}")
    log(f"Latent conditioning noise (v3e): z_noise_sigma={args.z_noise_sigma}")
    log(f"Posterior model (v4): posterior_model={args.posterior_model}"
        + (f"  mlp_dropout={args.mlp_dropout}" if args.posterior_model == "mlp" else ""))
    log(f"Flow conditioner dropout (v3f, flow_real only): flow_dropout={args.flow_dropout}")
    log(f"Drop finest UNet skip (v3h, both generators): drop_finest_skip={args.drop_finest_skip}")
    log(f"Mixup (v3b): use_mixup={args.use_mixup}  mixup_alpha={args.mixup_alpha}")

    # ── Optimizers ────────────────────────────────────────────────────────────
    opt_G   = torch.optim.Adam(
        list(G_sr.parameters()) + list(G_rs.parameters()),
        lr=args.lr_gan, betas=(0.5, 0.999),
    )
    opt_critic = torch.optim.Adam(
        list(D_R.parameters()) + list(D_S.parameters()),
        lr=args.lr_gan, betas=(0.5, 0.9),
    )
    opt_sim = torch.optim.AdamW(
        list(E_sim.parameters()) + list(flow_sim.parameters()),
        lr=args.lr_npe,
    )
    opt_real = torch.optim.AdamW(
        list(E_real.parameters()) + list(flow_real.parameters()),
        lr=args.lr_npe,
    )

    # ── CSV logger ────────────────────────────────────────────────────────────
    if args.resume:
        existing = sorted(run_dir.glob("train_log_*.csv"))
        csv_path = existing[-1] if existing else run_dir / f"train_log_{ts}.csv"
        csv_fh   = open(csv_path, "a")
    else:
        csv_path = run_dir / f"train_log_{ts}.csv"
        csv_fh   = open(csv_path, "w")
        csv_fh.write("epoch,phase,npe_sim,npe_srs,gap,npe_real,npe_real_val,L_adv,L_cyc,L_id,L_info_G,L_real_G,"
                     "smooth_sr,smooth_rs,loss_G,w1_R,w1_S,gp_R,gp_S,loss_critic,delta_waves,delta_scal,"
                     "lam_info,lam_adv,lam_real,cov_rap,cov_ras,calib_score,"
                     "probe_r2_full,probe_r2_low,probe_r2_high\n")

    # ── Training loop ─────────────────────────────────────────────────────────
    end_epoch = args.start_epoch + args.max_epochs - 1
    best_calib_score = -float("inf")
    best_calib_epoch = None
    for epoch in range(1, args.max_epochs + 1):
        abs_epoch = args.start_epoch + epoch - 1

        if   abs_epoch <= flow_end:  phase = "flow-warmup"
        elif abs_epoch <= enc_end:   phase = "enc-warmup"
        else:                        phase = "joint"

        lam_info = (lambda_info_schedule(abs_epoch, joint_start, end_epoch, args.info_ramp)
                    * args.lam_info_max if phase == "joint" else 0.0)
        lam_adv = (lambda_info_schedule(abs_epoch, joint_start, end_epoch, args.adv_ramp)
                    * args.lam_adv_max if phase == "joint" else 0.0)
        lam_real = (lambda_info_schedule(abs_epoch, joint_start, end_epoch, args.real_ramp)
                    * args.lam_real_max if phase == "joint" else 0.0)

        # Freeze / unfreeze
        for p in E_sim.parameters():     p.requires_grad = (phase != "flow-warmup")
        for p in flow_sim.parameters():  p.requires_grad = (phase != "enc-warmup")
        for p in E_real.parameters():    p.requires_grad = (phase == "joint")
        for p in flow_real.parameters(): p.requires_grad = (phase == "joint")
        for p in G_sr.parameters():      p.requires_grad = (phase == "joint")
        for p in G_rs.parameters():      p.requires_grad = (phase == "joint")
        for p in D_R.parameters():       p.requires_grad = (phase == "joint")
        for p in D_S.parameters():       p.requires_grad = (phase == "joint")

        enc_npe_sum = G_loss_sum = critic_loss_sum = npe_srs_sum = npe_real_sum = 0.0
        adv_sum = cyc_sum = id_sum = info_g_sum = real_g_sum = smooth_sr_sum = smooth_rs_sum = 0.0
        w1_R_sum = w1_S_sum = gp_R_sum = gp_S_sum = dw_sum = ds_sum = 0.0
        n_batches = 0

        real_iter = iter(real_dl)

        def sample_real(n):
            if args.use_mixup:
                return mixup_real(real_beats_gpu, n, args.mixup_alpha, device)
            idx = torch.randint(0, len(real_train_x), (n,))
            return real_train_x[idx].to(device)

        for theta, x_s in sim_dl:
            theta = theta.to(device)
            x_s   = x_s.to(device)

            try:
                x_r = next(real_iter).to(device)
            except StopIteration:
                real_iter = iter(real_dl)
                x_r = next(real_iter).to(device)

            # ── 1. Critic inner loop (joint only) ─────────────────────────
            if phase == "joint":
                critic_loss_ep = w1_R_ep = w1_S_ep = gp_R_ep = gp_S_ep = 0.0
                critic_params = list(D_R.parameters()) + list(D_S.parameters())
                for _ in range(args.n_critic):
                    x_r_c = sample_real(x_s.shape[0])
                    opt_critic.zero_grad()
                    critic_loss, critic_info = loss_critics(
                        G_sr, G_rs, D_R, D_S, x_s, x_r_c, args.gp_weight, device,
                        wave_only=args.freeze_scalars,
                    )
                    critic_loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic_params, 1.0)
                    opt_critic.step()
                    critic_loss_ep += critic_loss.item()
                    w1_R_ep += critic_info["w1_R"]; w1_S_ep += critic_info["w1_S"]
                    gp_R_ep += critic_info["gp_R"]; gp_S_ep += critic_info["gp_S"]
                critic_loss_sum += critic_loss_ep / args.n_critic
                w1_R_sum += w1_R_ep / args.n_critic; w1_S_sum += w1_S_ep / args.n_critic
                gp_R_sum += gp_R_ep / args.n_critic; gp_S_sum += gp_S_ep / args.n_critic

            # ── 2. Generator step (joint only) ────────────────────────────
            if phase == "joint":
                opt_G.zero_grad()
                lam_info_G = 0.0 if args.no_info_in_G else lam_info
                G_loss, G_info = loss_generator(
                    G_sr, G_rs, D_R, D_S, E_sim, flow_sim, E_real, flow_real,
                    x_s, x_r, theta, args.lam_cyc, args.lam_id, lam_info_G, lam_adv,
                    lam_real, args.lam_smooth,
                    wave_only=args.freeze_scalars,
                    clamp_info_gap=args.clamp_info_gap,
                )
                G_loss.backward()
                # v3b: decoupled per-generator clipping (was one combined-norm call over
                # both G_sr and G_rs) -- v3's ep397-399 divergence traced specifically to
                # G_rs's own weights going pathological while G_sr stayed normal; a combined
                # clip would rescale G_sr's healthy gradient by the same factor as G_rs's
                # exploding one instead of isolating the blowup to G_rs alone.
                torch.nn.utils.clip_grad_norm_(G_sr.parameters(), 1.0)
                torch.nn.utils.clip_grad_norm_(G_rs.parameters(), 1.0)
                opt_G.step()
                G_loss_sum  += G_loss.item()
                adv_sum     += G_info["adv"]
                cyc_sum     += G_info["cyc"]
                id_sum      += G_info["id"]
                info_g_sum  += G_info["info"]
                real_g_sum  += G_info["real"]
                smooth_sr_sum += G_info["smooth_sr"]
                smooth_rs_sum += G_info["smooth_rs"]
                dw_sum      += G_info["delta_w"]
                ds_sum      += G_info["delta_s"]

            # ── 3. Sim posterior step (all phases) ────────────────────────
            opt_sim.zero_grad()

            if phase == "joint":
                with torch.no_grad():
                    if args.freeze_scalars:
                        waves_srs = G_rs(G_sr(x_s[:, :_WAVE_DIM]))
                        x_srs_detached = torch.cat([waves_srs, x_s[:, _WAVE_DIM:]], dim=1)
                    else:
                        x_srs_detached = G_rs(G_sr(x_s))
            else:
                x_srs_detached = None

            NPE_loss, NPE_info = loss_sim_posterior(
                E_sim, flow_sim, x_s, theta, x_srs_detached, lam_info,
            )
            NPE_loss.backward()
            torch.nn.utils.clip_grad_norm_(list(E_sim.parameters()) + list(flow_sim.parameters()), 1.0)
            opt_sim.step()

            enc_npe_sum  += NPE_info.get("npe_sim", 0.0)
            npe_srs_sum  += NPE_info.get("npe_srs", 0.0)

            # ── 4. Real posterior step (joint only) ───────────────────────
            if phase == "joint":
                opt_real.zero_grad()
                with torch.no_grad():
                    if args.freeze_scalars:
                        waves_sr = G_sr(x_s[:, :_WAVE_DIM])
                        x_sr_detached = torch.cat([waves_sr, x_s[:, _WAVE_DIM:]], dim=1)
                    else:
                        x_sr_detached = G_sr(x_s)

                real_loss, real_info = loss_real_posterior(E_real, flow_real, x_sr_detached, theta,
                                                           z_noise_sigma=args.z_noise_sigma)
                real_loss.backward()
                torch.nn.utils.clip_grad_norm_(list(E_real.parameters()) + list(flow_real.parameters()), 1.0)
                opt_real.step()
                npe_real_sum += real_info["npe_real"]

            n_batches += 1

        # ── Validation npe_real (held-out sims, never trained on) ───────────
        # G_sr(x_val) -> encoder_real -> flow_real, same route as the real posterior step,
        # but on manifest_test.json data. .eval() on all three so spectral-norm's power-
        # iteration buffers (which only update `if self.training`) aren't perturbed by a
        # batch that was never actually trained on; .train() restored right after so the
        # rest of the script's behavior is unaffected.
        npe_real_val = float("nan")
        if val_ds is not None and phase == "joint":
            G_sr.eval(); E_real.eval(); flow_real.eval()
            with torch.no_grad():
                val_idx   = torch.randint(0, len(val_ds), (min(args.batch_size, len(val_ds)),))
                theta_val = val_ds.theta[val_idx].to(device)
                x_val     = val_ds.x[val_idx].to(device)
                if args.freeze_scalars:
                    waves_sr_val = G_sr(x_val[:, :_WAVE_DIM])
                    x_sr_val = torch.cat([waves_sr_val, x_val[:, _WAVE_DIM:]], dim=1)
                else:
                    x_sr_val = G_sr(x_val)
                npe_real_val = (-flow_real.log_prob(theta_val, condition=E_real(x_sr_val)).mean()).item()
            G_sr.train(); E_real.train(); flow_real.train()

        # ── Calibration checkpoint (real patients, Rap/Ras 90% CI coverage) ─────
        # Rap/Ras have directly-measured ground truth on real patients (PVR/SVR from
        # measured pressures+flow), unlike Cas/Eap (model-fit, less reliable) -- so
        # this measures calibration on the actual target population directly,
        # unlike npe_real_val (still logged above as a diagnostic, but no longer
        # drives checkpoint selection -- it's blind to posterior width/overconfidence,
        # see experiments.csv). Computed on the TRAIN subset only (real_train_x) when
        # --real-held-out-frac > 0 -- otherwise every real patient's waveform is
        # already used unsupervised in D_R/D_S/L_id/L_cyc, so calib_score computed
        # over all patients could soft-leak through that channel the way
        # npe_real_val's genuinely untouched held-out sims never could. Only every
        # --calib-every epochs: len(real_train_x) patients x --calib-n-samples flow
        # samples each is much more expensive than npe_real_val.
        cov_rap = cov_ras = calib_score = float("nan")
        if phase == "joint" and abs_epoch % args.calib_every == 0:
            G_sr.eval(); E_real.eval(); flow_real.eval()
            rap_samples_all, ras_samples_all = [], []
            with torch.no_grad():
                for i in range(0, len(real_train_x), args.batch_size):
                    x_chunk = real_train_x[i:i + args.batch_size].to(device)
                    if args.freeze_scalars:
                        waves_sr_c = G_sr(x_chunk[:, :_WAVE_DIM])
                        x_sr_chunk = torch.cat([waves_sr_c, x_chunk[:, _WAVE_DIM:]], dim=1)
                    else:
                        x_sr_chunk = G_sr(x_chunk)
                    z_chunk = E_real(x_sr_chunk)
                    for j in range(z_chunk.shape[0]):
                        s = flow_real.sample((args.calib_n_samples,),
                                             condition=z_chunk[j:j + 1]).squeeze(1).cpu().numpy()
                        rap_samples_all.append(s[:, rap_idx])
                        ras_samples_all.append(s[:, ras_idx])
            G_sr.train(); E_real.train(); flow_real.train()

            rap_samples_all = np.stack(rap_samples_all)  # (802, calib_n_samples)
            ras_samples_all = np.stack(ras_samples_all)

            def _coverage90(samples_all, gt_arr, valid):
                lo = np.percentile(samples_all, 5, axis=1)
                hi = np.percentile(samples_all, 95, axis=1)
                return float(((gt_arr[valid] >= lo[valid]) & (gt_arr[valid] <= hi[valid])).mean())

            cov_rap = _coverage90(rap_samples_all, real_gt_rap, rap_valid)
            cov_ras = _coverage90(ras_samples_all, real_gt_ras, ras_valid)
            close_rap = 1.0 - abs(cov_rap - 0.90)
            close_ras = 1.0 - abs(cov_ras - 0.90)
            calib_score = 2 * close_rap * close_ras / (close_rap + close_ras + 1e-9)

            if calib_score > best_calib_score:
                best_calib_score = calib_score
                best_calib_epoch = abs_epoch

            if calib_score > args.calib_threshold:
                thresh_ckpt_dir = run_dir / "checkpoints" / f"{ts}_calib_ep{abs_epoch}"
                save_checkpoint(thresh_ckpt_dir, E_sim, flow_sim, E_real, flow_real, G_sr, G_rs, D_R, D_S)
                log(f"  calib_score={calib_score:.4f} > {args.calib_threshold} -> saved {thresh_ckpt_dir}")

        if args.ckpt_every and phase == "joint" and abs_epoch % args.ckpt_every == 0:
            d = run_dir / "checkpoints" / f"{ts}_ep{abs_epoch}"
            save_checkpoint(d, E_sim, flow_sim, E_real, flow_real, G_sr, G_rs, D_R, D_S)
            log(f"  snapshot -> {d.name}")

        # ── Live steganography probe (RidgeCV on G_sr's residual -> theta) ──────
        # Same cadence as the calibration check above, on the same held-out val_ds
        # (fixed random_state for the probe's own train/test split, so the R2
        # trajectory across epochs isn't confounded by the split itself changing
        # epoch to epoch). Live version of eval_stego_probe_v3.py's post-hoc probe
        # -- see experiments.csv (v3 reruns row) for what the post-hoc numbers
        # found (decodable theta signal in G_sr's residual, worse in collapsed
        # checkpoints) and why this exists: watching it during training instead of
        # only inferring it after the fact from calibration collapse.
        probe_r2_full = probe_r2_low = probe_r2_high = float("nan")
        if val_ds is not None and phase == "joint" and abs_epoch % args.calib_every == 0:
            G_sr.eval()
            with torch.no_grad():
                x_val_all = val_ds.x.to(device)
                if args.freeze_scalars:
                    waves_sr_all = G_sr(x_val_all[:, :_WAVE_DIM])
                    x_sr_all = torch.cat([waves_sr_all, x_val_all[:, _WAVE_DIM:]], dim=1)
                else:
                    x_sr_all = G_sr(x_val_all)
                delta_val = (x_sr_all - x_val_all)[:, :_WAVE_DIM].view(-1, N_REDUCED_CHANNELS, T)
                low_val = F.avg_pool1d(delta_val, kernel_size=_PROBE_KERNEL, stride=1,
                                       padding=_PROBE_KERNEL // 2, count_include_pad=False)
                high_val = delta_val - low_val
            G_sr.train()

            theta_np = val_ds.theta.numpy()
            full_np = delta_val.cpu().numpy().reshape(len(theta_np), -1)
            low_np  = low_val.cpu().numpy().reshape(len(theta_np), -1)
            high_np = high_val.cpu().numpy().reshape(len(theta_np), -1)

            def _probe_r2(X):
                X_tr, X_te, y_tr, y_te = train_test_split(X, theta_np, test_size=0.25, random_state=0)
                model = RidgeCV(alphas=np.logspace(-2, 4, 13))
                model.fit(X_tr, y_tr)
                return float(r2_score(y_te, model.predict(X_te), multioutput='uniform_average'))

            probe_r2_full = _probe_r2(full_np)
            probe_r2_low  = _probe_r2(low_np)
            probe_r2_high = _probe_r2(high_np)

        # ── Epoch logging ─────────────────────────────────────────────────
        nb = max(n_batches, 1)
        npe_sim  = enc_npe_sum / n_batches
        npe_srs  = npe_srs_sum / n_batches
        npe_real = npe_real_sum / nb
        gap      = npe_srs - npe_sim
        G_loss_e      = G_loss_sum      / nb
        critic_loss_e = critic_loss_sum / nb
        adv_e    = adv_sum     / nb
        cyc_e    = cyc_sum     / nb
        id_e     = id_sum      / nb
        info_g_e = info_g_sum  / nb
        real_g_e = real_g_sum  / nb
        smooth_sr_e = smooth_sr_sum / nb
        smooth_rs_e = smooth_rs_sum / nb
        w1_R_e   = w1_R_sum    / nb
        w1_S_e   = w1_S_sum    / nb
        gp_R_e   = gp_R_sum    / nb
        gp_S_e   = gp_S_sum    / nb
        dw_e     = dw_sum      / nb
        ds_e     = ds_sum      / nb

        log(f"  ep {abs_epoch:3d}/{end_epoch}  [{phase}]"
            f"  npe_sim={npe_sim:.4f}  npe_srs={npe_srs:.4f}  gap={gap:+.4f}  npe_real={npe_real:.4f}"
            f"  npe_real_val={npe_real_val:.4f}"
            f"  L_adv={adv_e:.4f}  L_cyc={cyc_e:.4f}  L_id={id_e:.4f}  L_info={info_g_e:.4f}  L_real={real_g_e:.4f}"
            f"  smooth_sr={smooth_sr_e:.5f}  smooth_rs={smooth_rs_e:.5f}"
            f"  w1_R={w1_R_e:.4f}  w1_S={w1_S_e:.4f}  gp_R={gp_R_e:.4f}  gp_S={gp_S_e:.4f}"
            f"  |Δ|_w={dw_e:.4f}  |Δ|_s={ds_e:.4f}  λ_info={lam_info:.3f}  λ_adv={lam_adv:.3f}  λ_real={lam_real:.3f}"
            + (f"  cov_rap={cov_rap:.3f}  cov_ras={cov_ras:.3f}  calib_score={calib_score:.3f}"
               if not np.isnan(calib_score) else "")
            + (f"  probe_r2_full={probe_r2_full:.3f}  probe_r2_low={probe_r2_low:.3f}  "
               f"probe_r2_high={probe_r2_high:.3f}"
               if not np.isnan(probe_r2_full) else ""))
        csv_fh.write(f"{abs_epoch},{phase},{npe_sim:.6f},{npe_srs:.6f},{gap:.6f},{npe_real:.6f},"
                     f"{npe_real_val:.6f},"
                     f"{adv_e:.6f},{cyc_e:.6f},{id_e:.6f},{info_g_e:.6f},{real_g_e:.6f},"
                     f"{smooth_sr_e:.6f},{smooth_rs_e:.6f},{G_loss_e:.6f},"
                     f"{w1_R_e:.6f},{w1_S_e:.6f},{gp_R_e:.6f},{gp_S_e:.6f},{critic_loss_e:.6f},"
                     f"{dw_e:.6f},{ds_e:.6f},{lam_info:.4f},{lam_adv:.4f},{lam_real:.4f},"
                     f"{cov_rap:.6f},{cov_ras:.6f},{calib_score:.6f},"
                     f"{probe_r2_full:.6f},{probe_r2_low:.6f},{probe_r2_high:.6f}\n")
        csv_fh.flush()

    # ── Save checkpoints ──────────────────────────────────────────────────────
    ckpt_dir = run_dir / "checkpoints" / ts
    save_checkpoint(ckpt_dir, E_sim, flow_sim, E_real, flow_real, G_sr, G_rs, D_R, D_S)
    log(f"Saved checkpoints to {ckpt_dir}")
    if best_calib_score > -float("inf"):
        log(f"Best calib_score={best_calib_score:.4f} at epoch {best_calib_epoch} "
            f"(threshold checkpoints saved at every epoch where calib_score > "
            f"{args.calib_threshold}, see checkpoints/{ts}_calib_ep*)")

    # ── run_info (overwrite with full info on completion) ─────────────────────
    with open(run_dir / f"run_info_v{args.version}_{ts}.json", "w") as f:
        json.dump({
            "run": args.run, "version": args.version,
            "status": "done",
            "started": ts,
            "finished": f"{datetime.now():%Y%m%d-%H%M%S}",
            "command": " ".join(["train_spin.py"] + sys.argv[1:]),
            "git_hash": git_hash,
            "device": str(device),
            "schedule": {
                "flow_end": flow_end, "enc_end": enc_end,
                "joint_start": joint_start, "max_epochs": args.max_epochs,
                "info_ramp": args.info_ramp, "real_ramp": args.real_ramp,
            },
            "losses": {
                "lam_cyc": args.lam_cyc, "lam_id": args.lam_id,
                "lam_info_max": args.lam_info_max,
                "lam_real_max": args.lam_real_max,
                "lam_smooth": args.lam_smooth,
                "smooth_applies_to": "both G_sr and G_rs (v3c)",
                "z_noise_sigma": args.z_noise_sigma,
                "flow_dropout": args.flow_dropout,
                "drop_finest_skip": args.drop_finest_skip,
                "posterior_model": args.posterior_model,
                "mlp_dropout": args.mlp_dropout,
            },
            "flags": {
                "freeze_scalars": args.freeze_scalars,
                "clamp_info_gap": args.clamp_info_gap,
                "no_info_in_G": args.no_info_in_G,
                "use_mixup": args.use_mixup,
                "no_sv": args.no_sv,
            },
            "n_scalars": n_scalars,
            "mixup_alpha": args.mixup_alpha,
            "wdgrl": {
                "n_critic": args.n_critic,
                "gp_weight": args.gp_weight,
                "lam_adv_max": args.lam_adv_max,
                "adv_ramp": args.adv_ramp,
                "grad_clip_norm": "1.0, decoupled per-generator for G_sr/G_rs (v3b)",
            },
            "data": {
                "n_sims": args.n_sims, "n_val_sims": args.n_val_sims,
                "n_real_beats": len(real_ds), "n_real_beats_train": len(train_idx),
                "real_held_out_frac": args.real_held_out_frac,
                "real_held_out_seed": args.real_held_out_seed,
                "real_held_out_files": heldout_files,
                "sim_data_root": args.sim_data_root, "real_data": args.real_data,
            },
        }, f, indent=2)
    log("Done.")
    log_fh.close()
    csv_fh.close()


if __name__ == "__main__":
    main()
