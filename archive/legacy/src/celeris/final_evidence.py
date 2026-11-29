"""Read portable, frozen holdout evidence without executing the fitting workflow."""
from hashlib import sha256
from copy import deepcopy
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile

import pandas as pd

from .backtest import aggregate_metrics
from .finalization import POLICY_SHA256, _records, _score
from .storage import validate_artifacts


REQUIRED = {'final_policy', 'final_decision', 'final_evaluation_summary',
            'final_evaluation_prediction', 'final_evaluation_metric', 'final_evidence'}


def load_final_evidence(source, manifest):
    artifacts = {a['artifact_kind']: a for a in manifest['artifacts']}
    if not REQUIRED.intersection(artifacts) and not manifest.get('locked_evaluation_run'):
        return None
    if not REQUIRED.issubset(artifacts):
        raise ValueError('Incomplete frozen final evidence')
    # Hash every consumed file on every call; cache only semantic decoding of
    # those exact bytes and manifest. Filters/pagination never mutate the cache.
    validate_artifacts(source, {'artifacts': [artifacts[k] for k in REQUIRED]})
    return deepcopy(_decoded(str(source.resolve()), json.dumps(manifest, sort_keys=True), POLICY_SHA256))


@lru_cache(maxsize=2)
def _decoded(source, manifest_json, policy_digest):
    return _read_final_evidence(Path(source), json.loads(manifest_json))


def _read_final_evidence(source, manifest):
    artifacts = {a['artifact_kind']: a for a in manifest['artifacts']}
    if not REQUIRED.intersection(artifacts) and not manifest.get('locked_evaluation_run'):
        return None
    if not REQUIRED.issubset(artifacts):
        raise ValueError('Incomplete frozen final evidence')
    validate_artifacts(source, {'artifacts': [artifacts[k] for k in REQUIRED]})
    if (manifest.get('final_policy_sha256') != POLICY_SHA256
            or artifacts['final_policy']['sha256'] != POLICY_SHA256
            or manifest.get('checkpoint') != 'frozen_point_refit'
            or manifest.get('release_status') != 'incomplete_advanced_capabilities'
            or manifest.get('locked_evaluation_run') is not True):
        raise ValueError('Frozen final policy or release status mismatch')
    policy = json.loads((source / artifacts['final_policy']['relative_path']).read_text(encoding='utf-8'))
    if (manifest.get('selected_model') != policy['selected_model']
            or manifest.get('source_run_id') != policy['source_run_id']
            or manifest.get('source_manifest_sha256') != policy['source_manifest_sha256']
            or manifest.get('capabilities') != policy['capabilities']):
        raise ValueError('Frozen final selection or source lineage mismatch')
    with ZipFile(source / artifacts['final_evidence']['relative_path']) as zipped:
        names = zipped.namelist()
        if len(names) != len(set(names)):
            raise ValueError('Duplicate final evidence members')
        expected = {'evaluation_access.json'}
        manifests = {}
        for folder in ['freeze', 'prepared', 'evaluation']:
            name = folder + '/manifest.json'
            expected.add(name)
            info = json.loads(zipped.read(name))
            manifests[folder] = info
            if info['status'] != 'complete' or info['policy_sha256'] != POLICY_SHA256:
                raise ValueError('Incomplete or mismatched archived evaluation')
            for artifact in info['artifacts']:
                relative = artifact['relative_path']
                if not re.fullmatch(r'[a-zA-Z0-9_-]+\.[a-z]+', relative):
                    raise ValueError('Unsafe final evidence name')
                member = folder + '/' + relative
                if member in expected or sha256(zipped.read(member)).hexdigest() != artifact['sha256']:
                    raise ValueError('Final evidence artifact mismatch')
                expected.add(member)
        if set(names) != expected:
            raise ValueError('Unexpected final evidence inventory')
        digest = lambda name: sha256(zipped.read(name)).hexdigest()
        if (digest('freeze/policy.json') != POLICY_SHA256
                or digest('freeze/manifest.json') != manifest['final_freeze_manifest_sha256']
                or digest('evaluation/manifest.json') != manifest['final_evaluation_manifest_sha256']
                or manifests['prepared']['freeze_manifest_sha256'] != digest('freeze/manifest.json')
                or manifests['evaluation']['freeze_manifest_sha256'] != digest('freeze/manifest.json')
                or manifests['evaluation']['prepared_manifest_sha256'] != digest('prepared/manifest.json')
                or manifests['evaluation']['truth_access_receipt_sha256'] != digest('evaluation_access.json')):
            raise ValueError('Final evidence receipt lineage mismatch')
        for outer, inner in [('final_decision', 'freeze/decision.json'),
                             ('final_evaluation_summary', 'evaluation/summary.json')]:
            if artifacts[outer]['sha256'] != digest(inner):
                raise ValueError('Saved final summary differs from archived evidence')
        rows = pd.read_parquet(source / artifacts['final_evaluation_prediction']['relative_path'])
        if not rows.run_id.eq(manifest['run_id']).all():
            raise ValueError('Final evidence contains another run')
        archived = pd.read_parquet(BytesIO(zipped.read('evaluation/prediction.parquet')))
        pd.testing.assert_frame_equal(rows.drop(columns='run_id'), archived)
        prepared = pd.read_parquet(BytesIO(zipped.read('prepared/prediction.parquet')))
        pd.testing.assert_frame_equal(prepared, archived[prepared.columns])
        labels = archived.rename(columns={'target_month': 'month', 'actual_value': 'target_value',
                                          'actual_basis': 'target_basis', 'scoring_eligible': 'training_eligible'})
        recomputed, _ = _score(prepared, labels, policy)
        pd.testing.assert_frame_equal(archived, recomputed)
        summary = json.loads(zipped.read('evaluation/summary.json'))
        decision = json.loads(zipped.read('freeze/decision.json'))
        if (summary['metrics'] != _records(aggregate_metrics(archived))
                or summary['selected_model'] != policy['selected_model']
                or summary['selection_changed'] is not False
                or summary['capabilities'] != policy['capabilities']
                or decision['selected_model'] != policy['selected_model']):
            raise ValueError('Final metrics or selection differ from frozen policy')
    return {'rows': rows, 'summary': summary, 'decision': decision, 'policy': policy,
            'source_artifact_hashes': {k: artifacts[k]['sha256'] for k in sorted(REQUIRED)}}
