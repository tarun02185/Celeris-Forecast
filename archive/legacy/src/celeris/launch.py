"""Origin-local predecessor/launch support audit; no curve fitting or forecasting."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import logging
from pathlib import Path
import re
from uuid import uuid4

import numpy as np
import pandas as pd

from .backtest import DEVELOPMENT_ORIGINS, prediction_keys, snapshot
from .diagnostics import KEYS, attach_cohorts, records
from .features import origin_features
from .ingest import read_inputs
from .storage import file_hash, resolve_run, validate_artifacts, write_json

LOGGER = logging.getLogger(__name__)
POLICY_HASH = "429cba5a803310aee8a3cce08e89581bce4f30662f34b61fc968b449805d1240"
SCOPE = ["sku_id", "family", "region", "channel", "customer_name"]


def load_launch_protocol(path):
    policy = json.loads(Path(path).read_text(encoding="utf-8"))
    if sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest() != POLICY_HASH:
        raise ValueError("Launch audit requires the predeclared protocol")
    return policy


def measured_window(history, sku, region, start, end):
    calendar = pd.date_range(start, end, freq="MS")
    rows = history.loc[history.sku_id.eq(sku) & history.region.eq(region)].set_index("month")
    window = rows.reindex(calendar)
    value = pd.to_numeric(window.target_value, errors="coerce")
    eligible = (window.training_eligible.eq(True) & window.target_basis.isin(["known_requested", "shipment_proxy"])
                & np.isfinite(value) & value.ge(0))
    return pd.DataFrame({"month": calendar, "value": value.where(eligible).to_numpy(),
                         "measured": eligible.to_numpy(), "target_basis": window.target_basis.to_numpy()})


def pair_support(history, prelaunch_history, master, origin, baseline, policy):
    """One row per mapped successor/region; prelaunch_history is a cutoff-keyed snapshot map."""
    origin = pd.Timestamp(origin)
    if origin not in pd.to_datetime(list(DEVELOPMENT_ORIGINS)):
        raise ValueError("Launch audit only accepts frozen development origins")
    support, inputs, members = [], [], []
    identities = prediction_keys(history, origin)[SCOPE].drop_duplicates()
    for pair in master.loc[master.replaces_sku.notna()].itertuples():
        assignments = identities.loc[identities.sku_id.isin([pair.sku_id, pair.replaces_sku])]
        for region in sorted(assignments.region.unique()):
            support_id = f"{origin:%Y_%m}:{pair.sku_id}:{region}"
            launch = pair.launch_month
            last = launch + pd.DateOffset(months=policy["successor_window_months"] - 1)
            pre_end = launch - pd.DateOffset(months=1)
            pre_start = launch - pd.DateOffset(months=policy["predecessor_window_months"])
            before = prelaunch_history.get(pre_end, history.iloc[:0])
            pre = measured_window(before, pair.replaces_sku, region, pre_start, pre_end) if launch <= origin else pd.DataFrame(columns=["month", "value", "measured", "target_basis"])
            post = measured_window(history, pair.sku_id, region, launch, min(last, origin)) if launch <= origin else pre.copy()
            age = (post.month.dt.year - launch.year) * 12 + post.month.dt.month - launch.month if len(post) else pd.Series(dtype=int)
            counts = [int(post.loc[age.between(low, high), "measured"].sum()) for low, high, _ in policy["age_bands"]]
            pre_n, post_n = int(pre.measured.sum()), int(post.measured.sum())
            mean = float(pre.value.mean()) if pre_n else None
            if launch > origin:
                reason = "not_launched_at_origin"
            elif last > origin:
                reason = "first_year_not_mature"
            elif pre_n < policy["minimum_predecessor_observations"]:
                reason = "insufficient_predecessor_history"
            elif mean is None or mean <= 0:
                reason = "nonpositive_predecessor_mean"
            elif post_n < policy["minimum_successor_observations"] or any(n < band[2] for n, band in zip(counts, policy["age_bands"])):
                reason = "insufficient_successor_history"
            else:
                reason = None
            targets = baseline.loc[baseline.sku_id.eq(pair.sku_id) & baseline.region.eq(region)
                                   & baseline.target_month.between(launch, last)]
            support.append({"support_id": support_id, "origin_month": origin, "sku_id": pair.sku_id,
                "predecessor_sku": pair.replaces_sku, "region": region, "family": pair.family,
                "application": pair.application, "size_class": pair.size_class, "launch_month": launch,
                "predecessor_cutoff": pre_end if launch <= origin else pd.NaT,
                "first_year_end": last, "predecessor_observations": pre_n, "predecessor_mean": mean,
                "successor_observations": post_n, "band_1_3_observations": counts[0],
                "band_4_6_observations": counts[1], "band_7_12_observations": counts[2],
                "donor_eligible": reason is None, "donor_reason": reason,
                "development_target_rows": len(targets), "scored_target_rows": int(targets.scoring_eligible.sum())})
            for role, window, sku, cutoff in [("predecessor", pre, pair.replaces_sku, pre_end), ("successor", post, pair.sku_id, origin)]:
                if len(window):
                    inputs.append(window.assign(support_id=support_id, origin_month=origin, sku_id=sku,
                                               region=region, role=role, snapshot_cutoff=cutoff))
            members.append(assignments.loc[assignments.region.eq(region)].assign(support_id=support_id, origin_month=origin))
    columns = ["support_id", "origin_month", "sku_id", "predecessor_sku", "region", *policy["cohort"],
        "launch_month", "predecessor_cutoff", "first_year_end", "predecessor_observations", "predecessor_mean",
        "successor_observations", "band_1_3_observations", "band_4_6_observations", "band_7_12_observations",
        "donor_eligible", "donor_reason", "development_target_rows", "scored_target_rows"]
    rows = pd.DataFrame(support, columns=columns)
    donor_counts, donor_ids = [], []
    for row in rows.itertuples():
        donors = rows.loc[rows.donor_eligible & rows.sku_id.ne(row.sku_id)]
        for field in policy["cohort"]:
            donors = donors.loc[donors[field].eq(getattr(row, field))]
        ids = sorted(donors.sku_id.unique())
        donor_counts.append(len(ids))
        donor_ids.append(json.dumps(ids))
    rows["distinct_donor_skus"] = donor_counts
    rows["donor_skus_json"] = donor_ids
    rows["transfer_supported"] = rows.distinct_donor_skus.ge(policy["minimum_distinct_donor_skus"])
    inputs = pd.concat(inputs, ignore_index=True) if inputs else pd.DataFrame(columns=[
        "month", "value", "measured", "target_basis", "support_id", "origin_month", "sku_id", "region", "role", "snapshot_cutoff"])
    members = pd.concat(members, ignore_index=True) if members else pd.DataFrame(columns=SCOPE + ["support_id", "origin_month"])
    return rows, inputs, members


def audit_launches(archive, output, run_id=None, protocol=Path("config/launch_protocol.json")):
    policy = load_launch_protocol(protocol)
    source, parent = resolve_run(output, run_id)
    validate_artifacts(source, parent)
    if file_hash(archive) != parent.get("archive_sha256"):
        raise ValueError("Input archive differs from saved run")
    artifacts = {a["artifact_kind"]: a for a in parent["artifacts"]}
    required = ["backtest_prediction", "origin_feature", "backtest_snapshot"]
    if not set(required).issubset(artifacts):
        raise ValueError("Launch audit requires saved development backtests")
    predictions, features, snapshots = [pd.read_parquet(source / artifacts[n]["relative_path"]).drop(columns="run_id") for n in required]
    attach_cohorts(predictions, features)
    if set(predictions.origin_month) != set(pd.to_datetime(list(DEVELOPMENT_ORIGINS))):
        raise ValueError("Launch audit requires both frozen development origins")
    frames, _, _ = read_inputs(archive)
    cache, provenance, support, inputs, scopes = {}, [], [], [], []
    for origin in pd.to_datetime(list(DEVELOPMENT_ORIGINS)):
        LOGGER.info("Launch support %s: rebuilding origin history", origin.strftime("%Y-%m"))
        history, master, detail = snapshot(frames, origin.strftime("%Y-%m"))
        expected = snapshots.loc[snapshots.origin_month.eq(origin)]
        if len(expected) != 1 or expected.iloc[0].source_prefix_hash != detail["source_prefix_hash"]:
            raise ValueError("Launch audit source prefix differs from saved snapshot")
        rebuilt = origin_features(history, origin)
        baseline = predictions.loc[predictions.model_id.eq("B1") & predictions.origin_month.eq(origin)]
        keys = prediction_keys(history, origin).rename(columns={"month": "target_month"}).assign(origin_month=origin)
        try:
            pd.testing.assert_frame_equal(rebuilt.sort_values(["sku_id", "region"]).reset_index(drop=True),
                features.loc[features.origin_month.eq(origin), rebuilt.columns].sort_values(["sku_id", "region"]).reset_index(drop=True),
                check_dtype=False, check_exact=True)
            columns = KEYS + ["family", "channel", "customer_name"]
            pd.testing.assert_frame_equal(keys[columns].sort_values(KEYS).reset_index(drop=True),
                baseline[columns].sort_values(KEYS).reset_index(drop=True), check_dtype=False, check_exact=True)
        except AssertionError as error:
            raise ValueError("Launch audit features or commercial population differ from saved inputs") from error
        provenance.append(detail | {"role": "outer", "master_sha256": sha256(pd.util.hash_pandas_object(master, index=True).values.tobytes()).hexdigest()})
        for launch in master.loc[master.replaces_sku.notna() & master.launch_month.le(origin), "launch_month"].unique():
            cutoff = pd.Timestamp(launch) - pd.DateOffset(months=1)
            if cutoff not in cache:
                LOGGER.info("Launch support: rebuilding prelaunch cutoff %s", cutoff.strftime("%Y-%m"))
                try:
                    before, _, evidence = snapshot(frames, cutoff.strftime("%Y-%m"))
                    provenance.append(evidence | {"role": "prelaunch"})
                except ValueError as error:
                    if not str(error).startswith("No observations available"):
                        raise
                    before = history.iloc[:0]
                    provenance.append({"origin_month": cutoff, "role": "prelaunch", "availability": "no_available_observations"})
                cache[cutoff] = before
        rows, monthly, members = pair_support(history, cache, master, origin, baseline, policy)
        support.append(rows)
        inputs.append(monthly)
        scopes.append(members)
    rows = pd.concat(support, ignore_index=True)
    fold_status = []
    for origin in pd.to_datetime(list(DEVELOPMENT_ORIGINS)):
        fold = rows.loc[rows.origin_month.eq(origin)]
        supported_targets = int(fold.loc[fold.transfer_supported, "scored_target_rows"].sum())
        fold_status.append({"origin_month": origin, "pair_region_rows": len(fold),
            "eligible_donor_skus": int(fold.loc[fold.donor_eligible, "sku_id"].nunique()),
            "first_year_scored_targets": int(fold.scored_target_rows.sum()),
            "supported_scored_targets": supported_targets,
            "decision": "requires_candidate_predeclaration" if supported_targets else "no_go_insufficient_launch_support"})
    summary = {"source_run_id": parent["run_id"], "policy": policy, "folds": records(pd.DataFrame(fold_status)),
        "decision": "no_go_insufficient_launch_support" if any(f["supported_scored_targets"] == 0 for f in fold_status) else "requires_candidate_predeclaration",
        "limitations": ["No launch curve or cannibalization effect fitted; baseline forecasts remain unchanged.",
            "Static master dates and mappings have no publication vintage; planned launches are metadata assumptions.",
            "Regions of one successor are not independent launches; target SKU is excluded from its donor pool.",
            "Support counts use origin-available measured labels; missing months and estimated truth are excluded.",
            "Commercial filters select pair evidence through either member's origin-known assignment; donor support retains its declared full cohort."]}
    audit_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid4().hex[:8]
    root = Path(output).resolve() / "launch_support" / parent["run_id"]
    stage, final = root / (".staging_" + audit_id), root / audit_id
    stage.mkdir(parents=True, exist_ok=False)
    for name, frame in {"pair_support": rows, "launch_history_input": pd.concat(inputs, ignore_index=True),
                        "launch_scope": pd.concat(scopes, ignore_index=True), "launch_snapshot": pd.DataFrame(provenance)}.items():
        frame.to_parquet(stage / f"{name}.parquet", index=False)
    write_json(stage / "summary.json", summary)
    write_json(stage / "protocol.json", policy)
    manifest = {"schema_version": 1, "audit_id": audit_id, "source_run_id": parent["run_id"],
        "source_manifest_sha256": file_hash(source / "manifest.json"), "source_archive_sha256": parent["archive_sha256"],
        "source_artifact_hashes": {n: artifacts[n]["sha256"] for n in required}, "policy_sha256": POLICY_HASH,
        "implementation_sha256": {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        "artifacts": [{"artifact_kind": p.stem, "relative_path": p.name, "sha256": file_hash(p)} for p in sorted(stage.iterdir())]}
    write_json(stage / "manifest.json", manifest)
    validate_artifacts(stage, manifest)
    stage.rename(final)
    return final


def audit_order(path):
    # Pad legacy second-precision timestamps so they compare chronologically
    # with new microsecond IDs, rather than sorting by the random suffix.
    stamp, _, suffix = path.name.partition("Z_")
    return stamp.ljust(21, "0"), suffix


def resolve_launch_audit(output, source, parent, audit_id=None):
    root = Path(output).resolve() / "launch_support" / parent["run_id"]
    if audit_id is not None and not re.fullmatch(r"[a-zA-Z0-9_-]+", audit_id):
        raise ValueError("Invalid launch audit ID")
    choices = sorted((p for p in root.glob("*") if p.is_dir() and not p.name.startswith(".") and (p / "manifest.json").is_file()), key=audit_order)
    bundle = root / audit_id if audit_id else choices[-1] if choices else None
    if bundle is None or not (bundle / "manifest.json").is_file():
        raise FileNotFoundError("No launch support audit for this run. Run celeris launch-audit first.")
    info = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    hashes = {a["artifact_kind"]: a["sha256"] for a in parent["artifacts"]}
    if (info.get("schema_version") != 1 or info.get("audit_id") != bundle.name
            or info.get("source_run_id") != parent["run_id"] or info.get("policy_sha256") != POLICY_HASH
            or info.get("source_manifest_sha256") != file_hash(source / "manifest.json")
            or set(info.get("source_artifact_hashes", {})) != {"backtest_prediction", "origin_feature", "backtest_snapshot"}
            or any(hashes.get(n) != h for n, h in info.get("source_artifact_hashes", {}).items())):
        raise ValueError("Launch support lineage or policy mismatch")
    validate_artifacts(source, {"artifacts": [a for a in parent["artifacts"] if a["artifact_kind"] in info["source_artifact_hashes"]]})
    validate_artifacts(bundle, info)
    return bundle, info
