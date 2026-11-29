"""Explicit, byte-preserving evidence inventories for provisional packages.

This checks archival integrity and dependency lineage, not statistical validity.
Evidence tables remain opaque; serving endpoints apply their own policy checks.
"""
import json
from pathlib import Path
import re

from .storage import file_hash


BUNDLE_IDS = {
    'anomalies': 'detection_id', 'diagnostics': 'diagnostic_id',
    'event_calendars': 'event_calendar_id', 'intermittent': 'benchmark_id',
    'interval_comparisons': 'comparison_id', 'joint_path_comparisons': 'comparison_id',
    'launch_support': 'audit_id', 'reconciliations': 'reconciliation_id',
    'residual_banks': 'bank_id', 'uncertainty_support': 'audit_id',
    'scenarios': 'scenario_id', 'procurement_reviews': 'review_id',
}
BANK_DEPENDENTS = {'interval_comparisons', 'joint_path_comparisons'}
PLANNING_KINDS = {'scenarios', 'procurement_reviews'}


def bundle_key(value):
    parts = value.split('/') if isinstance(value, str) else []
    if (len(parts) != 2 or parts[0] not in BUNDLE_IDS
            or not re.fullmatch(r'[a-zA-Z0-9_-]{1,128}', parts[1])):
        raise ValueError('Evidence must be an allowlisted KIND/ID')
    return parts


def bundle_prefix(kind, bundle_id, run_id):
    if kind in PLANNING_KINDS:
        return f'outputs/{kind}/{bundle_id}'
    return f'outputs/{kind}/{run_id}/{bundle_id}'


def artifact_names(info):
    from .release import _safe_name
    names, kinds = set(), set()
    artifacts = info.get('artifacts')
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError('Missing evidence artifact inventory')
    for artifact in artifacts:
        name = _safe_name(artifact['relative_path'])
        kind = artifact.get('artifact_kind', name)
        if '/' in name or name.casefold() == 'manifest.json' or name.casefold() in names or kind in kinds:
            raise ValueError('Invalid or duplicate evidence artifact registration')
        names.add(name.casefold())
        kinds.add(kind)
    return ['manifest.json'] + [a['relative_path'] for a in artifacts]


def collect_evidence(output, parent, requests):
    """Resolve exact selections plus transitive dependencies, never newest bundles."""
    output = Path(output).resolve()
    pending = list(requests)
    descriptors, files = {}, {}
    while pending:
        kind, bundle_id = bundle_key(pending.pop())
        key = f'{kind}/{bundle_id}'
        if key in descriptors:
            continue
        prefix = bundle_prefix(kind, bundle_id, parent['run_id'])
        directory = output / Path(prefix).relative_to('outputs')
        if directory.resolve() != directory or any(p.is_symlink() for p in [directory, directory.parent, directory.parent.parent]):
            raise ValueError('Evidence directories must not use symlinks')
        info = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
        for name in artifact_names(info):
            file = directory / name
            if file.is_symlink() or not file.is_file() or file.resolve().parent != directory:
                raise ValueError('Evidence artifacts must be ordinary files inside their bundle')
            files[f'{prefix}/{name}'] = file
        descriptors[key] = {'kind': kind, 'id': bundle_id, 'manifest_sha256': file_hash(directory / 'manifest.json')}
        if kind in BANK_DEPENDENTS:
            pending.append(f"residual_banks/{info.get('bank_id', '')}")
    return [descriptors[key] for key in sorted(descriptors)], files


def verify_evidence(descriptors, parent, source_hash, entries, read):
    """Validate manifests against a verified byte inventory without decoding tables."""
    expected, selected, dependencies = set(), {}, []
    hashes = {a['artifact_kind']: a['sha256'] for a in parent['artifacts']}
    for descriptor in descriptors:
        if set(descriptor) != {'kind', 'id', 'manifest_sha256'}:
            raise ValueError('Invalid evidence selection descriptor')
        kind, bundle_id = bundle_key(f"{descriptor['kind']}/{descriptor['id']}")
        key = f'{kind}/{bundle_id}'
        if key.casefold() in selected:
            raise ValueError('Duplicate evidence selection')
        selected[key.casefold()] = descriptor['manifest_sha256']
        prefix = bundle_prefix(kind, bundle_id, parent['run_id'])
        manifest_name = f'{prefix}/manifest.json'
        if entries.get(manifest_name, {}).get('sha256') != descriptor['manifest_sha256']:
            raise ValueError('Evidence manifest integrity mismatch')
        info = json.loads(read(manifest_name))
        consumed = info.get('source_artifact_hashes')
        source_key = 'base_run_id' if kind in PLANNING_KINDS else 'source_run_id'
        if (info.get(BUNDLE_IDS[kind]) != bundle_id or info.get(source_key) != parent['run_id']
                or info.get('source_manifest_sha256') != source_hash
                or not isinstance(consumed, dict) or not consumed
                or any(hashes.get(name) != digest for name, digest in consumed.items())
                or ('source_archive_sha256' in info and info['source_archive_sha256'] != parent['archive_sha256'])):
            raise ValueError('Evidence source lineage mismatch')
        expected.update(f'{prefix}/{name}' for name in artifact_names(info))
        for artifact in info['artifacts']:
            item = entries.get(f"{prefix}/{artifact['relative_path']}", {})
            if (item.get('sha256') != artifact['sha256']
                    or ('byte_size' in artifact and item.get('byte_size') != artifact['byte_size'])):
                raise ValueError('Evidence artifact registration mismatch')
        if kind == 'procurement_reviews':
            from .scenarios import canonical
            from hashlib import sha256
            report = json.loads(read(f'{prefix}/review.json'))
            if (len(info['artifacts']) != 1 or info['artifacts'][0]['relative_path'] != 'review.json'
                    or report.get('review_id') != bundle_id or report.get('run_id') != parent['run_id']
                    or report.get('request', {}).get('base_run_id') != parent['run_id']
                    or report.get('source_manifest_sha256') != source_hash
                    or report.get('source_artifact_hashes') != consumed
                    or sha256(canonical(report.get('policy')).encode()).hexdigest() != info.get('policy_sha256')
                    or report.get('planning_available') is not False or report.get('status') != 'blocked'):
                raise ValueError('Procurement review content or readiness mismatch')
        if kind in BANK_DEPENDENTS:
            dependency = f"residual_banks/{info.get('bank_id', '')}"
            bundle_key(dependency)
            dependencies.append((dependency.casefold(), info.get('bank_manifest_sha256')))
    if any(key not in selected or selected[key] != digest for key, digest in dependencies):
        raise ValueError('Evidence bank dependency missing or mismatched')
    return expected
