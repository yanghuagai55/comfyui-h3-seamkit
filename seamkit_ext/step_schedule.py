# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 comfyui-h3-seamkit contributors
"""Optional per-step (per-sigma) differentiation for Track A (`Sol-Attn` + `Route 3`).

Disabled by default (`sol_step_profile = "off"`). When explicitly enabled, lets each
denoising step pick its own sparsity mode, `(tau, token_aug)`, layer U-shape schedule,
extra dense layers, and Route 3 A3 arming based on the current `sigma`:

* `"off"` — disabled, every step uses the node's base parameters (bit-identical to stock).
* `"early_fast_late_sharp"` — Pass-2 preset: high/mid noise steps (`sigma > 0.35`) run
  `u_shape_balanced` with `tau + 0.10, aug = 0` for maximum speed; final low-noise step
  (`sigma <= 0.35`) switches to `uniform`, `tau - 0.25` (floor `0.90`), `aug >= 64`,
  plus dense tail layers `48-49` to lock in native 1080p combat sharpness.
* `"high_dense_mid_fast_low_sharp"` — Pass-1 6-step preset: pure-noise composition steps
  (`sigma >= 0.90`) stay 100% dense; mid-noise (`0.35 < sigma < 0.90`) runs `u_shape_balanced`
  with `tau + 0.15, aug = 0`; final step (`sigma <= 0.35`) refines with `uniform`, `tau - 0.15`,
  `aug >= 64`.
* `"custom"` — user-defined rule string:
  `"0.75:sched=u_shape_balanced,dtau=0.10,aug=0; 0.0:sched=uniform,tau=1.00,aug=64,dense=48-49,a3=off"`
  Rules are matched in descending `sigma_ge` order (first rule with `cur_sigma >= sigma_ge`).
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "STEP_PROFILES",
    "SELF_GOVERNING_PROFILES",
    "StepRule",
    "StepDecision",
    "normalize_step_profile",
    "parse_step_rules",
    "resolve_step_decision",
]

STEP_PROFILES: tuple[str, ...] = (
    "off",
    "early_fast_late_sharp",
    "high_dense_mid_fast_low_sharp",
    "singlepass_15_fast",
    "singlepass_15_kernel_fast",
    "singlepass_15_kernel_safe",
    "singlepass_12_const_safe",
    "singlepass_6_pika_safe",
    "custom",
)

#: Presets whose rules explicitly declare dense vs sparse across the entire [0, 1] sigma
#: range and therefore govern sparsity directly without being prematurely clipped by legacy
#: `sol_max_sigma` / `sol_min_sigma` bounds.
SELF_GOVERNING_PROFILES: frozenset[str] = frozenset(
    (
        "singlepass_15_kernel_fast",
        "singlepass_15_kernel_safe",
        "singlepass_12_const_safe",
        "singlepass_6_pika_safe",
    )
)

_VALID_SCHEDULES = frozenset(("uniform", "u_shape_balanced", "u_shape_fast"))
_VALID_SINK_Q_MODES = frozenset(("audio_only", "full", "off"))


@dataclass(frozen=True)
class StepRule:
    """One sigma-threshold rule (`cur_sigma >= sigma_ge`)."""

    sigma_ge: float
    mode: str | None = None              # "dense" | "sparse" | None (keep base)
    tau: float | None = None             # absolute tau override
    dtau: float = 0.0                    # relative tau offset (ignored if `tau` is set)
    tau_min: float = 0.30
    tau_max: float = 3.00
    token_aug: int | None = None         # absolute token_aug override (64-aligned by caller)
    min_token_aug: int | None = None     # lower bound on token_aug
    layer_schedule: str | None = None    # "uniform" | "u_shape_balanced" | "u_shape_fast"
    extra_dense_spec: str = ""           # additional dense blocks spec (e.g. "48-49")
    a3_enabled: bool | None = None       # True / False / None (keep base)
    sink_q_mode: str | None = None       # "audio_only" | "full" | "off" | None (keep base)
    q_outlier_guard: float = 0.0         # SM89 kurtosis small-subject exact-row fraction (0=off)


@dataclass(frozen=True)
class StepDecision:
    """Resolved per-step override applied on top of `sol_cfg`."""

    force_dense: bool = False
    tau: float = 1.3
    token_aug: int = 64
    layer_schedule: str = "uniform"
    extra_dense_spec: str = ""
    a3_enabled: bool | None = None
    rule_label: str = ""
    sink_q_mode: str | None = None
    explicit_sparse: bool = False
    q_outlier_guard: float = 0.0


_PRESET_RULES: dict[str, tuple[StepRule, ...]] = {
    "early_fast_late_sharp": (
        StepRule(
            sigma_ge=0.3501,
            mode="sparse",
            dtau=0.10,
            token_aug=0,
            layer_schedule="u_shape_balanced",
        ),
        StepRule(
            sigma_ge=0.0,
            mode="sparse",
            dtau=-0.25,
            tau_min=0.90,
            min_token_aug=64,
            layer_schedule="uniform",
            extra_dense_spec="48-49",
        ),
    ),
    "high_dense_mid_fast_low_sharp": (
        StepRule(
            sigma_ge=0.90,
            mode="dense",
            a3_enabled=False,
        ),
        StepRule(
            sigma_ge=0.3501,
            mode="sparse",
            dtau=0.15,
            token_aug=0,
            layer_schedule="u_shape_balanced",
        ),
        StepRule(
            sigma_ge=0.0,
            mode="sparse",
            dtau=-0.15,
            tau_min=0.95,
            min_token_aug=64,
            layer_schedule="uniform",
        ),
    ),
    "singlepass_15_fast": (
        # Calibrated for MiniMax H3 single-pass `shift_video=12.0` (15 steps: σ = 1.000 -> 0.463).
        # High noise (steps 2-4 after dense steps 0-1): tight uniform lock
        StepRule(
            sigma_ge=0.96,
            mode="sparse",
            dtau=-0.15,
            tau_min=1.00,
            min_token_aug=64,
            layer_schedule="uniform",
        ),
        # Mid noise (steps 5-11): balanced U-shape with aug=64 (fast without smearing anime lineart)
        StepRule(
            sigma_ge=0.76,
            mode="sparse",
            dtau=0.05,
            min_token_aug=64,
            layer_schedule="u_shape_balanced",
        ),
        # Low-noise refinement (steps 12-13, σ=0.75/0.65): tight uniform + dense edge/tail blocks
        StepRule(
            sigma_ge=0.55,
            mode="sparse",
            dtau=-0.25,
            tau_min=0.95,
            min_token_aug=64,
            layer_schedule="uniform",
            extra_dense_spec="0-1,48-49",
        ),
        # Final step (step 14, σ=0.463 < 0.55): 100% dense (aligns with T8 end_percent=0.9, erases 128px seam)
        StepRule(
            sigma_ge=0.0,
            mode="dense",
            a3_enabled=False,
        ),
    ),
    "singlepass_15_kernel_fast": (
        # High-recall 3D-Morton single-pass 15-step kernel-accelerated preset (2C-稳健):
        # Step 0 (σ>=0.996): 100% dense to lock global composition
        StepRule(
            sigma_ge=0.996,
            mode="dense",
            a3_enabled=False,
        ),
        # Step 1 (0.990<=σ<0.996): high-recall sparse + aug=128 + dense edge/tail blocks + audio-only sink_q
        StepRule(
            sigma_ge=0.990,
            mode="sparse",
            tau=0.75,
            token_aug=128,
            layer_schedule="uniform",
            extra_dense_spec="0-1,48-49",
            sink_q_mode="audio_only",
        ),
        # Steps 2-4 (0.960<=σ<0.990): tight U-shape balanced + audio-only sink_q
        StepRule(
            sigma_ge=0.960,
            mode="sparse",
            tau=1.15,
            token_aug=64,
            layer_schedule="u_shape_balanced",
            sink_q_mode="audio_only",
        ),
        # Steps 5-11 (0.760<=σ<0.960): U-shape balanced (mid 30 layers auto aug=0, tau=1.60; edges aug=64)
        StepRule(
            sigma_ge=0.760,
            mode="sparse",
            tau=1.35,
            token_aug=64,
            layer_schedule="u_shape_balanced",
            sink_q_mode="audio_only",
        ),
        # Steps 12-13 (0.550<=σ<0.760): uniform tight refinement + dense edge/tail
        StepRule(
            sigma_ge=0.550,
            mode="sparse",
            tau=1.05,
            token_aug=64,
            layer_schedule="uniform",
            extra_dense_spec="0-1,48-49",
            sink_q_mode="audio_only",
        ),
        # Step 14 (σ<0.550): high-recall sparse refinement replacing slow dense final step
        StepRule(
            sigma_ge=0.0,
            mode="sparse",
            tau=0.75,
            token_aug=128,
            layer_schedule="uniform",
            extra_dense_spec="0-1,48-49",
            sink_q_mode="audio_only",
        ),
    ),
    "singlepass_15_kernel_safe": (
        # Structure-safe 3D-Morton single-pass 15-step preset (Plan B — recommended default):
        # Steps 0-1 (σ>=0.990): keep BOTH opening composition steps 100% dense
        #   so global straight lines / background architecture never crack.
        StepRule(
            sigma_ge=0.990,
            mode="dense",
            a3_enabled=False,
        ),
        # Steps 2-4 (0.960<=σ<0.990): uniform tight lock (ALL 50 layers keep aug=64 so
        #   parallel vertical fence/railing bars never blur or fuse) + full prefix sink_q.
        StepRule(
            sigma_ge=0.960,
            mode="sparse",
            tau=1.15,
            token_aug=64,
            layer_schedule="uniform",
            sink_q_mode="full",
            q_outlier_guard=0.08,
        ),
        # Steps 5-11 (0.760<=σ<0.960): uniform aug=64 + kurtosis outlier guard (no aug=0 blind spot)
        StepRule(
            sigma_ge=0.760,
            mode="sparse",
            tau=1.25,
            token_aug=64,
            layer_schedule="uniform",
            sink_q_mode="full",
            q_outlier_guard=0.08,
        ),
        # Steps 12-13 (0.550<=σ<0.760): uniform tight refinement + dense edge/tail
        StepRule(
            sigma_ge=0.550,
            mode="sparse",
            tau=1.00,
            token_aug=64,
            layer_schedule="uniform",
            extra_dense_spec="0-1,48-49",
            sink_q_mode="full",
            q_outlier_guard=0.10,
        ),
        # Step 14 (σ<0.550): 100% dense final refinement (locks fine wires/seams, aligns with T1/T2)
        StepRule(
            sigma_ge=0.0,
            mode="dense",
            a3_enabled=False,
        ),
    ),
    "singlepass_12_const_safe": (
        # Architecture-native Top-1 preset calibrated for 11-12 step `beta(0.6,0.6)` + `CONST-2M` ODE
        # (ZERO TeaCache, 2d_frame Morton, full prefix sink_q, uniform aug>=64 with ZERO aug=0
        #  blind spot, plus SM89 kurtosis small-subject guard for distant faces & fine calligraphy):
        # Step 0 (σ>=0.999, exact σ=1.0): 100% dense to lock global composition & perspective
        StepRule(
            sigma_ge=0.999,
            mode="dense",
            a3_enabled=False,
        ),
        # Step 1 (0.994<=σ<0.999, e.g. β12 σ=0.9975 / β11 σ=0.9971):
        #   Boundary Dense (blocks 0-3, 46-49) + high-recall uniform Sol (tau=1.00, aug=128)
        StepRule(
            sigma_ge=0.994,
            mode="sparse",
            tau=1.00,
            token_aug=128,
            layer_schedule="uniform",
            extra_dense_spec="0-3,46-49",
            sink_q_mode="full",
            q_outlier_guard=0.10,
        ),
        # Steps 2-4 (0.960<=σ<0.994, e.g. β12 σ=0.9917/0.9825/0.9694):
        #   uniform tight geometry lock (ALL 50 layers keep aug=64 + kurtosis guard)
        StepRule(
            sigma_ge=0.960,
            mode="sparse",
            tau=1.10,
            token_aug=64,
            layer_schedule="uniform",
            sink_q_mode="full",
            q_outlier_guard=0.10,
        ),
        # Steps 5-8 (0.780<=σ<0.960, e.g. β12 σ=0.9504/0.9234/0.8830/0.8206):
        #   uniform mid-noise window (removed u_shape_balanced aug=0 blind spot so distant faces
        #   and small text keep full token_aug=64 + SM89 kurtosis small-subject protection)
        StepRule(
            sigma_ge=0.780,
            mode="sparse",
            tau=1.20,
            token_aug=64,
            layer_schedule="uniform",
            sink_q_mode="full",
            q_outlier_guard=0.10,
        ),
        # Steps 9-10 (0.400<=σ<0.780, e.g. β12 σ=0.7207/0.5487):
        #   uniform low-noise refinement + dense edge/tail blocks + kurtosis guard
        StepRule(
            sigma_ge=0.400,
            mode="sparse",
            tau=1.00,
            token_aug=64,
            layer_schedule="uniform",
            extra_dense_spec="0-3,46-49",
            sink_q_mode="full",
            q_outlier_guard=0.10,
        ),
        # Final step (σ<0.400, e.g. β12 σ=0.2707 / β11 σ=0.3032):
        #   Boundary Dense (blocks 0-3, 46-49) + ultra-tight Sol (tau=0.90, aug=128) + 12% guard
        StepRule(
            sigma_ge=0.0,
            mode="sparse",
            tau=0.90,
            token_aug=128,
            layer_schedule="uniform",
            extra_dense_spec="0-3,46-49",
            sink_q_mode="full",
            q_outlier_guard=0.12,
        ),
    ),
    "singlepass_6_pika_safe": (
        # Calibrated strictly to Pika H3 Flex official 6-NFE contract:
        #   knots 1000/750/500/250/100/40/0 @ video_shift=12.0, audio_shift=3.0, sampler=lcm
        #   sigmas: [1.000000, 0.972973, 0.923077, 0.800000, 0.571429, 0.333333, 0.0]
        # Step 0 (σ=1.000): 100% dense to lock global layout, subject count & reference identity
        StepRule(
            sigma_ge=0.990,
            mode="dense",
            a3_enabled=False,
        ),
        # Step 1 (σ=0.973): Boundary Dense (0-3,46-49) + high-recall uniform Sol (tau=1.00, aug=128)
        StepRule(
            sigma_ge=0.950,
            mode="sparse",
            tau=1.00,
            token_aug=128,
            layer_schedule="uniform",
            extra_dense_spec="0-3,46-49",
            sink_q_mode="full",
            q_outlier_guard=0.10,
        ),
        # Steps 2-3 (σ=0.923, 0.800): uniform mid-noise geometry & motion lock + kurtosis guard
        StepRule(
            sigma_ge=0.700,
            mode="sparse",
            tau=1.15,
            token_aug=64,
            layer_schedule="uniform",
            sink_q_mode="full",
            q_outlier_guard=0.10,
        ),
        # Step 4 (σ=0.571): low-noise detail refinement + Boundary Dense (0-3,46-49) + kurtosis guard
        StepRule(
            sigma_ge=0.450,
            mode="sparse",
            tau=1.00,
            token_aug=64,
            layer_schedule="uniform",
            extra_dense_spec="0-3,46-49",
            sink_q_mode="full",
            q_outlier_guard=0.10,
        ),
        # Step 5 (σ=0.333): final detail lock — Boundary Dense + tight Sol (tau=0.90, aug=128) + 12% guard
        StepRule(
            sigma_ge=0.0,
            mode="sparse",
            tau=0.90,
            token_aug=128,
            layer_schedule="uniform",
            extra_dense_spec="0-3,46-49",
            sink_q_mode="full",
            q_outlier_guard=0.12,
        ),
    ),
}


def normalize_step_profile(profile: str | None) -> str:
    p = str(profile or "off").strip().lower()
    return p if p in STEP_PROFILES else "off"


def parse_step_rules(spec: str | None) -> tuple[StepRule, ...]:
    """Parse `"sigma_ge:k=v,k=v; ..."` into rules sorted descending by `sigma_ge`."""
    raw = str(spec or "").strip()
    if not raw:
        return ()

    rules: list[StepRule] = []
    for seg in raw.replace("\n", ";").split(";"):
        part = seg.strip()
        if not part or ":" not in part:
            continue
        sig_str, body = part.split(":", 1)
        try:
            sig_ge = float(sig_str.strip())
        except ValueError:
            continue

        mode = None
        tau = None
        dtau = 0.0
        tau_min = 0.30
        tau_max = 3.00
        token_aug = None
        min_token_aug = None
        layer_schedule = None
        extra_dense_spec = ""
        a3_enabled = None
        sink_q_mode = None
        q_outlier_guard = 0.0

        for kv in body.split(","):
            tok = kv.strip()
            if not tok:
                continue
            if "=" not in tok:
                low = tok.lower()
                if low in ("dense", "sparse"):
                    mode = low
                continue
            k, v = (x.strip() for x in tok.split("=", 1))
            kl = k.lower()
            vl = v.lower()
            if kl == "mode" and vl in ("dense", "sparse"):
                mode = vl
            elif kl == "tau":
                try:
                    tau = float(v)
                except ValueError:
                    pass
            elif kl == "dtau":
                try:
                    dtau = float(v)
                except ValueError:
                    pass
            elif kl == "tau_min":
                try:
                    tau_min = float(v)
                except ValueError:
                    pass
            elif kl == "tau_max":
                try:
                    tau_max = float(v)
                except ValueError:
                    pass
            elif kl in ("aug", "token_aug"):
                try:
                    token_aug = max(0, int(v))
                except ValueError:
                    pass
            elif kl in ("min_aug", "min_token_aug"):
                try:
                    min_token_aug = max(0, int(v))
                except ValueError:
                    pass
            elif kl in ("sched", "schedule", "layer_schedule") and vl in _VALID_SCHEDULES:
                layer_schedule = vl
            elif kl in ("dense", "dense_blocks"):
                extra_dense_spec = v
            elif kl in ("a3", "route3"):
                if vl in ("1", "true", "on", "yes"):
                    a3_enabled = True
                elif vl in ("0", "false", "off", "no"):
                    a3_enabled = False
            elif kl in ("sink_q", "sink_q_mode") and vl in _VALID_SINK_Q_MODES:
                sink_q_mode = vl
            elif kl in ("qguard", "q_outlier_guard"):
                try:
                    q_outlier_guard = max(0.0, min(0.50, float(v)))
                except ValueError:
                    pass

        rules.append(
            StepRule(
                sigma_ge=sig_ge,
                mode=mode,
                tau=tau,
                dtau=dtau,
                tau_min=tau_min,
                tau_max=tau_max,
                token_aug=token_aug,
                min_token_aug=min_token_aug,
                layer_schedule=layer_schedule,
                extra_dense_spec=extra_dense_spec,
                a3_enabled=a3_enabled,
                sink_q_mode=sink_q_mode,
                q_outlier_guard=q_outlier_guard,
            )
        )

    rules.sort(key=lambda r: r.sigma_ge, reverse=True)
    return tuple(rules)


def resolve_step_decision(
    profile: str | None,
    custom_rules_spec: str | None,
    *,
    cur_sigma: float | None,
    base_tau: float,
    base_aug: int,
    base_schedule: str,
) -> StepDecision | None:
    """Resolve per-step overrides for `cur_sigma`. Returns `None` when disabled or unmatched."""
    prof = normalize_step_profile(profile)
    if prof == "off" or cur_sigma is None:
        return None

    rules = parse_step_rules(custom_rules_spec) if prof == "custom" else _PRESET_RULES.get(prof, ())
    if not rules:
        return None

    sig = float(cur_sigma)
    matched: StepRule | None = None
    for rule in rules:
        if sig >= rule.sigma_ge - 1e-6:
            matched = rule
            break
    if matched is None:
        return None

    if matched.mode == "dense":
        return StepDecision(
            force_dense=True,
            tau=float(base_tau),
            token_aug=int(base_aug),
            layer_schedule="uniform",
            extra_dense_spec=matched.extra_dense_spec,
            a3_enabled=False if matched.a3_enabled is None else matched.a3_enabled,
            rule_label=f"{prof}@sigma>={matched.sigma_ge:.2f}->dense",
        )

    if matched.tau is not None:
        eff_tau = float(matched.tau)
    else:
        eff_tau = float(base_tau) + float(matched.dtau)
    eff_tau = max(float(matched.tau_min), min(float(matched.tau_max), eff_tau))

    eff_aug = int(base_aug) if matched.token_aug is None else int(matched.token_aug)
    if matched.min_token_aug is not None:
        eff_aug = max(eff_aug, int(matched.min_token_aug))

    eff_sched = matched.layer_schedule if matched.layer_schedule is not None else str(base_schedule)
    sink_tag = f",sink_q={matched.sink_q_mode}" if matched.sink_q_mode else ""
    qg_tag = f",qguard={matched.q_outlier_guard:.2f}" if matched.q_outlier_guard > 0.0 else ""
    return StepDecision(
        force_dense=False,
        tau=eff_tau,
        token_aug=eff_aug,
        layer_schedule=eff_sched,
        extra_dense_spec=matched.extra_dense_spec,
        a3_enabled=matched.a3_enabled,
        rule_label=f"{prof}@sigma>={matched.sigma_ge:.2f}->tau={eff_tau:.2f},aug={eff_aug},{eff_sched}{sink_tag}{qg_tag}",
        sink_q_mode=matched.sink_q_mode,
        explicit_sparse=(matched.mode == "sparse"),
        q_outlier_guard=float(matched.q_outlier_guard),
    )
