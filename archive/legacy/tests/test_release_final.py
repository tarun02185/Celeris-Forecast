import json
from zipfile import ZipFile

from fastapi.testclient import TestClient
import pytest

from celeris.api import create_app
from celeris.procurement import ProcurementReview, save_review
from celeris.release import POINT_FORMAT, POINT_LIMITATIONS, package_run, restore_package, verify_package
from celeris.storage import file_hash
from test_final_evidence import saved_final
from test_finalization import final_fixture
from test_pipeline_api import tiny_run
from test_repairs_prices_backtest import temporal_frames
from test_release import source_repo


@pytest.mark.parametrize('with_review', [False, True])
def test_final_package_preserves_evaluation_and_blocked_planning(saved_final, source_repo, tmp_path, with_review):
    output, run, _ = saved_final
    selections = []
    if with_review:
        review = save_review(output, ProcurementReview(base_run_id=run.name, name='No inventory assumptions',
                                                        start_month='2026-11', end_month='2026-12'))
        selections.append('procurement_reviews/' + review['review_id'])
    before = {p: file_hash(p) for p in output.rglob('*') if p.is_file()}
    package = tmp_path / 'point.zip'
    package_run(output, package, source_repo, run.name, evidence=selections)
    assert all(file_hash(p) == digest for p, digest in before.items())
    assert verify_package(package)['submission_rows'] == 19
    with ZipFile(package) as zipped:
        manifest = json.loads(zipped.read('package_manifest.json'))
        assert manifest['format'] == POINT_FORMAT and manifest['limitations'] == POINT_LIMITATIONS
        assert manifest['final_release'] is False
        assert len(manifest['evidence_bundles']) == int(with_review)
    restored = tmp_path / 'restored'
    restore_package(package, restored)
    with TestClient(create_app(restored / 'outputs')) as client:
        result = client.get('/api/final-evaluation').json()
        assert result['total'] == 19 and result['metrics'][0]['model_id'] == 'B2'
        assert result['policy']['capabilities']['procurement'].startswith('blocked')
        assert client.get('/api/export/submission?scope=current_filters&sku=absent').content == (run / 'submission.csv').read_bytes()
    with pytest.raises(FileExistsError):
        restore_package(package, restored)


def test_point_package_cannot_claim_complete_release(saved_final, source_repo, tmp_path):
    output, run, _ = saved_final
    package = tmp_path / 'point.zip'
    package_run(output, package, source_repo, run.name)
    damaged = tmp_path / 'complete.zip'
    with ZipFile(package) as original, ZipFile(damaged, 'w') as changed:
        for name in original.namelist():
            data = original.read(name)
            if name == 'package_manifest.json':
                metadata = json.loads(data)
                metadata['final_release'] = True
                data = json.dumps(metadata).encode()
            changed.writestr(name, data)
    with pytest.raises(ValueError, match='final-release claim'):
        verify_package(damaged)
