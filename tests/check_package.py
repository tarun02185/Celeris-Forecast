"""Exercise the extracted API, including every retained view and complete exports."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / 'src'))
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from celeris.api import create_app
from celeris.storage import file_hash, resolve_run
from celeris.submission import verify


def main():
    verified = verify(root)
    run, manifest = resolve_run(root / 'outputs')
    report = {'verification': verified, 'api_checks': []}
    with TestClient(create_app(root / 'outputs', root / 'ui/dist')) as client:
        def get(path):
            result = client.get(path)
            assert result.status_code == 200, (path, result.status_code, result.text[:500])
            report['api_checks'].append(path)
            return result
        for endpoint in ['health', 'run', 'runs', 'filters', 'overview', 'history', 'forecast', 'quality',
                         'issues', 'mix', 'seasonal', 'anomalies/timeline', 'lifecycle', 'stockouts',
                         'exceptions', 'anomalies', 'drivers', 'reconciliation', 'downloads', 'prices', 'backtests']:
            get('/api/' + endpoint)
        issue = get('/api/issues?limit=1').json()['rows'][0]['issue_id']
        assert get('/api/evidence/' + issue).json()['source_rows']
        anomaly = get('/api/anomalies?limit=1').json()['anomalies'][0]['anomaly_id']
        get('/api/anomalies/' + anomaly)
        filters = get('/api/filters').json()['filters']
        from urllib.parse import urlencode
        for name, field in [('family', 'family'), ('sku', 'sku_id'), ('region', 'region'),
                            ('channel', 'channel'), ('customer', 'customer_name')]:
            value = filters[field][0]
            query = urlencode({name: value})
            get('/api/overview?' + query)
            get('/api/accuracy?' + query)
            get('/api/history?' + query)
        for group in ['overall', 'horizon', 'family', 'region', 'actual_basis']:
            get('/api/accuracy?group_by=' + group)
        metrics = get('/api/accuracy').json()['metrics']
        assert {r['model_id'] for r in metrics} == {'B2', 'C_25', 'V2_A_TW15'}
        assert all(r['n'] == 87447 and r['predicted_rows'] == 108452 for r in metrics)
        expected = {'B2': .3460444434, 'C_25': .3322363388, 'V2_A_TW15': .3151565516}
        assert all(abs(r['wape'] - expected[r['model_id']]) < 1e-9 for r in metrics)
        for origin in ['2022-12', '2023-08']:
            get('/api/accuracy?origin=' + origin)
        assert client.get('/api/accuracy?origin=2025-03').status_code == 422
        for kind in ['forecast', 'cleaned_history', 'backtest_predictions', 'metrics',
                     'quality_issues', 'expert_anomalies', 'reconciliation']:
            preview = get('/api/export-preview/' + kind).json()
            export = get('/api/export/' + kind + '?scope=current_filters')
            with ZipFile(BytesIO(export.content)) as archive:
                metadata = json.loads(archive.read('metadata.json'))
                data = archive.read(kind + '.csv')
            assert sha256(data).hexdigest() == metadata['csv_sha256'] == preview['csv_sha256']
            assert len(pd.read_csv(BytesIO(data))) == metadata['row_count'] == preview['row_count']
        response = get('/api/export/submission?sku=not-a-real-sku&scope=current_filters')
        assert sha256(response.content).hexdigest() == file_hash(run / 'submission.csv')
        assert len(pd.read_csv(BytesIO(response.content))) == 58219
        overview = get('/api/overview').json()
        forecast = pd.read_parquet(run / 'forecast.parquet')
        assert overview['exported_forecast_units'] == int(forecast.forecast_integer.sum())
        assert np.isclose(overview['forecast_units'], forecast.point.sum())
        assert len(overview['history']) == 94 and len(overview['forecast']) == 19
        for route in ['/overview', '/demand', '/planning', '/evidence']:
            assert '<div id="root">' in get(route).text
        assert client.get('/api/not-real').status_code == 404
        assert client.get('/api/run?run_id=../../other').status_code == 409
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
