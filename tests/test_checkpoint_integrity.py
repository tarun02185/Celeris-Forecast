import json

import pytest

from celeris import submission_models
from celeris.storage import file_hash


def test_checkpoint_refuses_changed_training_artifacts(tmp_path):
    artifact = tmp_path / 'model.cbm'
    artifact.write_bytes(b'verified saved model')
    checkpoint = {
        'archive_sha256': '7a32aff920c94ed363280ed31c7236fe49ebc302978acbab830bfba82192c395',
        'source_sha256': {}, 'files': {'model.cbm': file_hash(artifact)},
    }
    (tmp_path / 'checkpoint.json').write_text(json.dumps(checkpoint))
    artifact.write_bytes(b'changed saved model')
    with pytest.raises(ValueError, match='artifact changed'):
        submission_models.load_checkpoint(tmp_path)


def test_checkpoint_refuses_path_traversal(tmp_path):
    checkpoint = {
        'archive_sha256': '7a32aff920c94ed363280ed31c7236fe49ebc302978acbab830bfba82192c395',
        'source_sha256': {}, 'files': {'../outside.cbm': 'irrelevant'},
    }
    (tmp_path / 'checkpoint.json').write_text(json.dumps(checkpoint))
    with pytest.raises(ValueError, match='artifact changed'):
        submission_models.load_checkpoint(tmp_path)
