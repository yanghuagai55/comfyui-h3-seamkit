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
    "custom",
)

_VALID_SCHEDULES = frozenset(("uniform", "u_shape_balanced", "u_shape_fast"))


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
    return StepDecision(
        force_dense=False,
        tau=eff_tau,
        token_aug=eff_aug,
        layer_schedule=eff_sched,
        extra_dense_spec=matched.extra_dense_spec,
        a3_enabled=matched.a3_enabled,
        rule_label=f"{prof}@sigma>={matched.sigma_ge:.2f}->tau={eff_tau:.2f},aug={eff_aug},{eff_sched}",
    )
