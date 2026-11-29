import copy
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from celeris.api import create_app
from celeris.backtest import evaluate_baselines, prediction_keys
from celeris.launch import audit_launches, audit_order, load_launch_protocol, pair_support, resolve_launch_audit
from celeris.storage import RunWriter, file_hash, resolve_run, validate_artifacts
from test_repairs_prices_backtest import temporal_frames

PROTOCOL = Path(__file__).resolve().parents[1] / "config" / "launch_protocol.json"


def test_launch_audit_order_uses_time_before_random_suffix():
    legacy = Path('20261128T140849Z_ffffffff')
    earlier = Path('20261128T140849000001Z_ffffffff')
    later = Path('20261128T140849000002Z_00000000')
    next_second = Path('20261128T140850Z_00000000')
    assert sorted([later, next_second, legacy, earlier], key=audit_order) == [legacy, earlier, later, next_second]


def support_fixture():
    master = pd.DataFrame({"sku_id": ["P", "A", "B", "C", "D"], "replaces_sku": [None, "P", "P", "P", "P"],
        "family": "F", "application": "EV", "size_class": "small",
        "launch_month": pd.to_datetime(["2019-01", "2021-01", "2021-01", "2021-01", "2022-09"])})
    rows = []
    for sku in master.itertuples():
        for region in ["India", "Europe"]:
            for month in pd.date_range(max(sku.launch_month, pd.Timestamp("2020-01")), "2022-12", freq="MS"):
                rows.append({"month": month, "sku_id": sku.sku_id, "region": region, "family": "F",
                    "channel": "Direct OEM", "customer_name": "Acme", "target_value": 10.,
                    "target_basis": "shipment_proxy", "training_eligible": True})
    history = pd.DataFrame(rows)
    pre = {pd.Timestamp("2020-12"): history.loc[history.month.le("2020-12")],
           pd.Timestamp("2022-08"): history.loc[history.month.le("2022-08")]}
    baseline = prediction_keys(history, "2022-12").rename(columns={"month": "target_month"}).assign(scoring_eligible=True)
    return history, pre, master, baseline


def test_launch_donors_count_distinct_skus_and_exclude_target():
    history, pre, master, baseline = support_fixture()
    support, inputs, scope = pair_support(history, pre, master, "2022-12", baseline, load_launch_protocol(PROTOCOL))
    target = support.loc[support.sku_id.eq("D")]
    assert target.distinct_donor_skus.eq(3).all() and target.transfer_supported.all()
    assert target.scored_target_rows.eq(8).all()
    assert target.donor_reason.eq("first_year_not_mature").all()
    assert support.loc[support.sku_id.eq("A"), "distinct_donor_skus"].eq(2).all()
    assert support.loc[support.sku_id.eq("A"), "donor_eligible"].all()
    assert inputs.month.le(inputs.snapshot_cutoff).all()
    assert set(scope.sku_id) == {"P", "A", "B", "C", "D"}
    one = master.loc[master.sku_id.isin(["P", "A", "D"])]
    support, _, _ = pair_support(history, pre, one, "2022-12", baseline, load_launch_protocol(PROTOCOL))
    assert support.loc[support.sku_id.eq("D"), "distinct_donor_skus"].eq(1).all()  # Not two regions.


def test_launch_gaps_zeros_estimates_and_future_launches():
    history, pre, master, baseline = support_fixture()
    policy = load_launch_protocol(PROTOCOL)
    changed = history.copy()
    changed.loc[changed.sku_id.eq("A") & changed.month.between("2021-01", "2021-03"), "training_eligible"] = False
    changed.loc[changed.sku_id.eq("B") & changed.month.between("2021-01", "2021-04"), "target_basis"] = "estimated"
    changed.loc[changed.sku_id.eq("C"), "target_value"] = 0.  # Valid measured zeros count as support.
    support, _, _ = pair_support(changed, pre, master, "2022-12", baseline, policy)
    assert support.loc[support.sku_id.isin(["A", "B"]), "donor_reason"].eq("insufficient_successor_history").all()
    assert support.loc[support.sku_id.eq("C"), "donor_eligible"].all()
    zero_pre = {k: v.assign(target_value=0.) for k, v in pre.items()}
    support, _, _ = pair_support(history, zero_pre, master, "2022-12", baseline, policy)
    assert support.loc[support.sku_id.eq("A"), "donor_reason"].eq("nonpositive_predecessor_mean").all()
    future = master.copy()
    future.loc[future.sku_id.eq("D"), "launch_month"] = pd.Timestamp("2027-06")
    support, inputs, _ = pair_support(history, pre, future, "2022-12", baseline, policy)
    assert support.loc[support.sku_id.eq("D"), "donor_reason"].eq("not_launched_at_origin").all()
    assert not inputs.support_id.str.contains(":D:").any()
    with pytest.raises(ValueError, match="frozen"):
        pair_support(history, pre, master, "2025-04", baseline, policy)
    empty, inputs, members = pair_support(history, pre, master.iloc[:1], "2022-12", baseline, policy)
    assert empty.empty and inputs.empty and members.empty


@pytest.fixture
def launch_run(temporal_frames, tmp_path):
    frames = copy.deepcopy(temporal_frames)
    successor = frames["train"].loc[frames["train"].Date.ge("2022-01")].copy()
    successor["SKU_ID"] = "PMP-002"
    successor["Record_ID"] = successor.Record_ID + "S"
    frames["train"] = pd.concat([frames["train"], successor], ignore_index=True)
    revision = frames["train"].loc[frames["train"].SKU_ID.eq("PMP-001") & frames["train"].Date.eq("2021-08")].copy()
    revision[["Units_Sold", "Revenue_USD", "Load_Timestamp"]] = ["999", "9990", "2022-03-01"]
    frames["train"] = pd.concat([frames["train"], revision], ignore_index=True)
    frames["sku_master"] = pd.concat([frames["sku_master"], frames["sku_master"].assign(
        SKU_ID="PMP-002", Launch_Date="2022-01", Replaces_SKU="PMP-001")], ignore_index=True)
    frames["test"] = pd.DataFrame({"Date": ["2026-11"], "SKU_ID": ["PMP-002"], "Region": ["India"]})
    frames["sample_submission"] = frames["test"].assign(Units_Sold_Forecast=0)
    frames["macro_indicators"] = pd.DataFrame({"Date": ["2022-01"], "ISM_Manufacturing_PMI": ["50"]})
    archive = tmp_path / "source.zip"
    with ZipFile(archive, "w") as zipped:
        for name, frame in frames.items():
            zipped.writestr(name + ".csv", frame.to_csv(index=False))
    tables, _ = evaluate_baselines(frames)
    writer = RunWriter(tmp_path, "fixture")
    for name, frame in tables.items():
        writer.table(name, frame)
    writer.publish({"run_id": "fixture", "status": "complete", "archive_sha256": file_hash(archive)})
    return tmp_path, archive, writer.final


def test_launch_bundle_reproduction_immutability_and_integrity(launch_run):
    root, archive, source = launch_run
    before = {p.name: file_hash(p) for p in source.iterdir()}
    pointer = (root / "active_run.json").read_bytes()
    bundle = audit_launches(archive, root, protocol=PROTOCOL)
    source, parent = resolve_run(root)
    resolved, info = resolve_launch_audit(root, source, parent)
    assert resolved == bundle
    validate_artifacts(bundle, info)
    assert len(info["artifacts"]) == 6
    support = pd.read_parquet(bundle / "pair_support.parquet")
    assert support.donor_eligible.all()
    assert support.predecessor_mean.eq(10).all()  # August 2021 correction arrived only after launch.
    assert support.distinct_donor_skus.eq(0).all()
    assert json.loads((bundle / "summary.json").read_text())["decision"] == "no_go_insufficient_launch_support"
    second = audit_launches(archive, root, protocol=PROTOCOL)
    assert second != bundle
    for name in ["pair_support.parquet", "launch_history_input.parquet", "launch_scope.parquet", "summary.json"]:
        assert (bundle / name).read_bytes() == (second / name).read_bytes()
    assert resolve_launch_audit(root, source, parent, bundle.name)[0] == bundle
    assert before == {p.name: file_hash(p) for p in source.iterdir()}
    assert pointer == (root / "active_run.json").read_bytes()
    with pytest.raises(ValueError, match="Invalid"):
        resolve_launch_audit(root, source, parent, "../escape")
    with pytest.raises(FileNotFoundError):
        resolve_launch_audit(root, source, parent, "absent")
    wrong = root / "wrong.zip"
    wrong.write_bytes(archive.read_bytes() + b"wrong")
    with pytest.raises(ValueError, match="archive differs"):
        audit_launches(wrong, root, protocol=PROTOCOL)
    with (bundle / "pair_support.parquet").open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="integrity"):
        resolve_launch_audit(root, source, parent, bundle.name)


def test_launch_audit_excludes_future_loads_and_locked_inputs(launch_run, monkeypatch):
    from celeris.ingest import read_inputs
    root, archive, _ = launch_run
    original = audit_launches(archive, root, protocol=PROTOCOL)
    frames, profile, hashes = read_inputs(archive)
    future = pd.to_datetime(frames["train"].Load_Timestamp, format="mixed").ge("2023-09-01")
    frames["train"].loc[future, ["Units_Sold", "Revenue_USD", "Customer_Name"]] = ["999999", "9999990", "Future"]
    frames["inventory_stockouts"] = pd.concat([frames["inventory_stockouts"],
        frames["inventory_stockouts"].assign(Date="2025-04", Requested_Units="999999")], ignore_index=True)
    monkeypatch.setattr("celeris.launch.read_inputs", lambda _: (frames, profile, hashes))
    repeated = audit_launches(archive, root, protocol=PROTOCOL)
    for name in ["pair_support.parquet", "launch_history_input.parquet", "launch_scope.parquet", "summary.json"]:
        assert (original / name).read_bytes() == (repeated / name).read_bytes()


def test_launch_api_scopes_pinning_and_evidence_integrity(launch_run):
    root, archive, _ = launch_run
    with TestClient(create_app(root)) as client:
        assert client.get('/api/launch-support').status_code == 409
        first = audit_launches(archive, root, protocol=PROTOCOL)
        second = audit_launches(archive, root, protocol=PROTOCOL)
        assert client.get('/api/launch-support').json()['launch_audit_id'] == second.name
        pinned = {'run_id': 'fixture', 'launch_audit_id': first.name}
        listing = client.get('/api/launch-support', params=pinned | {'limit': 1}).json()
        assert listing['launch_audit_id'] == first.name and listing['total'] == 2 and len(listing['rows']) == 1
        identity = listing['rows'][0]['support_id']
        detail = client.get('/api/launch-support/' + identity, params=pinned).json()
        assert detail['observations'] and detail['support']['predecessor_mean'] == 10
        for field, value in {'family': 'Parts', 'sku': 'PMP-001', 'region': 'India', 'channel': 'Direct OEM', 'customer': 'Acme'}.items():
            assert client.get('/api/launch-support', params=pinned | {field: value}).json()['total'] == 2
            assert client.get('/api/launch-support', params=pinned | {field: 'unknown'}).json()['rows'] == []
        assert client.get('/api/launch-support/' + identity, params=pinned | {'customer': 'unknown'}).status_code == 404
        assert client.get('/api/launch-support', params=pinned | {'origin': '2023-08'}).json()['total'] == 1
        assert client.get('/api/launch-support', params=pinned | {'origin': '2025-04'}).status_code == 422
        assert client.get('/api/launch-support?launch_audit_id=../escape').status_code == 422
        assert client.get('/api/launch-support?launch_audit_id=absent').status_code == 409
        with (first / 'pair_support.parquet').open('ab') as stream:
            stream.write(b'tampered')
        assert client.get('/api/launch-support', params=pinned).status_code == 409


def test_lifecycle_api_static_dates_unique_counts_and_assignment_filters(tmp_path):
    writer = RunWriter(tmp_path, 'lifecycle')
    master = pd.DataFrame({'sku_id': ['P', 'S', 'E'], 'family': 'Parts', 'application': 'EV', 'size_class': 'small',
        'launch_month': pd.to_datetime(['2020-01', '2027-03', '2021-01']),
        'eol_month': pd.to_datetime(['2026-10', None, '2025-12']), 'replaces_sku': [None, 'P', None]})
    observations = pd.DataFrame({'sku_id': ['P', 'P', 'E'], 'family': 'Parts', 'region': ['India', 'Europe', 'India'],
        'channel': 'Direct OEM', 'customer_name': ['Acme', 'Other', 'Acme']})
    future = pd.DataFrame({'sku_id': ['S', 'S'], 'family': 'Parts', 'region': ['India', 'Europe'],
        'channel': 'Direct OEM', 'customer_name': 'Acme'})
    for name, frame in {'dim_sku': master, 'observation': observations, 'test_key': future}.items():
        writer.table(name, frame)
    writer.catalog()
    writer.publish({'run_id': 'lifecycle', 'status': 'complete', 'cutoff_month': '2026-10',
        'config': {'history_start': '2019-01', 'forecast_end': '2028-05'}})
    with TestClient(create_app(tmp_path)) as client:
        result = client.get('/api/lifecycle').json()
        assert result['summary'] == {'skus': 3, 'planned_launches': 1, 'ending_in_horizon': 1, 'mapped_successors': 1}
        rows = {r['sku_id']: r for r in result['rows']}
        assert rows['S']['stage'] == 'planned' and rows['P']['stage'] == 'active' and rows['E']['stage'] == 'ended'
        assert rows['P']['successor_skus'] == ['S'] and rows['S']['predecessor_eol_month'].startswith('2026-10')
        assert client.get('/api/lifecycle?sku=S&region=India&channel=Direct%20OEM&customer=Acme&family=Parts').json()['total'] == 1
        assert client.get('/api/lifecycle?sku=P&region=India&customer=Other').json()['rows'] == []
        assert client.get('/api/lifecycle?sku=P&sku=S&region=India').json()['total'] == 2
        assert client.get('/api/lifecycle?customer=absent').json()['summary']['skus'] == 0
        assert client.get('/api/lifecycle?limit=1&offset=1').json()['total'] == 3
        assert len(client.get('/api/lifecycle?limit=1&offset=1').json()['rows']) == 1
