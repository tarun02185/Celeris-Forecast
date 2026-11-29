"""Create the standalone source tree without changing the original implementation.

Run once when updating the submission fork; hand-maintained submission modules
are deliberately not overwritten. Payload assembly is a separate command.
"""
import ast
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'submission'


def selected_source(name, functions=None, remove_imports=()):
    source = (ROOT / 'src/celeris' / (name + '.py')).read_text(encoding='utf-8')
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    remove = set()
    for node in tree.body:
        if ((functions is not None and isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name not in functions)
                or (isinstance(node, ast.ImportFrom) and node.module in remove_imports)):
            remove.update(range(node.lineno - 1, node.end_lineno))
    return ''.join(line for i, line in enumerate(lines) if i not in remove)


def main():
    package = DEST / 'src/celeris'
    package.mkdir(parents=True, exist_ok=True)
    for name in ['__init__', 'cleaning', 'contracts', 'forecast', 'features', 'training',
                 'backtest', 'ingest', 'ledger', 'references', 'repairs', 'prices',
                 'enrichment', 'challenger_features', 'detectors', 'driver_analysis',
                 'stockouts', 'exceptions', 'reconciliation', 'exports', 'storage', 'objective_models']:
        shutil.copyfile(ROOT / 'src/celeris' / (name + '.py'), package / (name + '.py'))
    model = selected_source('model', {'constrained_prediction'}, {'backtest'})
    model = model.replace('Original M1 CPU CatBoost benchmark; no promotion or experimental normalizer.',
                          'Shared lifecycle and short-history constraints for the retained models.')
    model = model.replace('model_id="M1"', 'model_id="TW15_PRODUCTION"')
    (package / 'model.py').write_text(model, encoding='utf-8')
    # Original production admission and feature arithmetic, without original-run dependencies.
    production = selected_source('production', {'ProductionExamples', 'production_forecast'},
                                 {'experiment_evidence', 'objective_preflight', 'objective_protocol', 'pipeline'})
    production = production.replace('validate_policy(policy)', 'assert policy["origin"] == CUTOFF')
    (package / 'production.py').write_text(production, encoding='utf-8')
    validation = selected_source('pipeline', {'validate_run', 'validate_saved_contract'})
    (package / 'pipeline.py').write_text(validation, encoding='utf-8')
    # Read-only dashboard routes. The original API and every original model stay intact.
    api = (ROOT / 'src/celeris/api.py').read_text(encoding='utf-8')
    tree = ast.parse(api)
    unwanted = {'scenario_error', 'check_scenario', 'lifespan', 'same_origin_planning',
                'require_event_calendar', 'require_intervals', 'scoped_intervals',
                'require_joint_paths', 'require_launch', 'scoped_launch',
                'experiment_selection', 'experiment_detail', 'experiment_export', 'experiments',
                'final_evaluation', 'intervals', 'joint_paths'}
    imports = {'scenarios', 'procurement', 'event_calendar', 'intervals', 'joint_path_evidence',
               'launch', 'final_evidence'}
    lines = api.splitlines(keepends=True)
    remove = set()
    for node in ast.walk(tree):
        if ((isinstance(node, ast.ImportFrom) and node.module in imports)
                or (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                    node.name in unwanted or any(token in node.name for token in ['scenario', 'procurement', 'event_calendar', 'launch_detail', 'launch_support'])))):
            start = min([node.lineno] + [d.lineno for d in getattr(node, 'decorator_list', [])])
            remove.update(range(start - 1, node.end_lineno))
    api = ''.join(line for i, line in enumerate(lines) if i not in remove)
    api = api.replace('    scenario_service = ScenarioService(output)\n', '').replace('    app.state.scenarios = scenario_service\n', '')
    api = api.replace(', lifespan=lifespan', '')
    start = api.index("            if kind in {'final_predictions'")
    end = api.index("            elif kind == 'reconciliation':", start)
    api = api[:start] + api[end:].replace("            elif kind == 'reconciliation':", "            if kind == 'reconciliation':", 1)
    api = api.replace('Literal["B1", "B2", "M1", "M1F"]', 'Literal["B2", "C_25", "V2_A_TW15"]')
    # All three models use the same already validated development population.
    api = api.replace('dimensions = ["model_id", "origin_month"] +', 'dimensions = ["model_id"] +')
    (package / 'api.py').write_text(api, encoding='utf-8')
    objective = (package / 'objective_models.py').read_text(encoding='utf-8')
    objective = re.sub(r'OBJECTIVES = \{.*?\n\}', 'OBJECTIVES = {"V2_A_TW15": "Tweedie:variance_power=1.5"}', objective, flags=re.S)
    (package / 'objective_models.py').write_text(objective, encoding='utf-8')
    # Preserve all visible dashboard workspaces, remove unused research components.
    ui = DEST / 'ui'
    ui.mkdir(exist_ok=True)
    for name in ['package.json', 'package-lock.json', 'tsconfig.json', 'vite.config.ts', 'index.html']:
        shutil.copyfile(ROOT / 'ui' / name, ui / name)
    shutil.copytree(ROOT / 'ui/public', ui / 'public', dirs_exist_ok=True)
    omitted = {'scenarios.tsx', 'procurement.tsx', 'intervals.tsx', 'jointPaths.tsx', 'finalEvaluation.tsx', 'experiments.tsx', 'eventCalendar.tsx'}
    (ui / 'src').mkdir(exist_ok=True)
    for path in (ROOT / 'ui/src').iterdir():
        if path.name not in omitted:
            shutil.copyfile(path, ui / 'src' / path.name)
    p = ui / 'src/workspaces.tsx'
    s = p.read_text(encoding='utf-8')
    s = re.sub(r"^import .* from './(?:intervals|jointPaths|finalEvaluation|experiments|eventCalendar|lifecycle)';\n", '', s, flags=re.M)
    s = re.sub(r'  const models = .*;', "  const models = ['B2', 'C_25', 'V2_A_TW15'];", s)
    s = s.replace("? params.get('origin')! : '2023-08'", "? params.get('origin')! : ''")
    s = s.replace('<option value="2022-12">', '<option value="">Both origins (pooled)</option><option value="2022-12">')
    s = s.replace('<Experiments params={params}/>{manifest.locked_evaluation_run && <FinalEvaluation params={params}/>}<IntervalEvidence params={params}/><JointPathEvidence params={params}/>', '')
    s = s.replace('<EventCalendar params={params}/>', '').replace('<EventCalendarDownload params={params}/>', '')
    s = re.sub(r'^  const launch = .*\n', '', s, flags=re.M)
    s = s.replace("launch ? 'launch-support/' + encodeURIComponent(issue!.slice(7)) : ", '').replace('anomaly || launch || stockout', 'anomaly || stockout')
    s = re.sub(r'^  if \(launch\).*\n', '', s, flags=re.M)
    s = s.replace('See saved experiments in Accuracy', 'See model comparison in Accuracy').replace('with B1 short-history fallbacks', 'with seasonal short-history fallbacks')
    p.write_text(s, encoding='utf-8')
    p = ui / 'src/lifecycle.tsx'
    s = p.read_text(encoding='utf-8')
    s = s.replace("import { useEffect } from 'react';\n", '')
    s = re.sub(r'^const readable = .*\n', '', s, flags=re.M)
    start, end = s.index('  const audit ='), s.index('  return <><Status', s.index('  const audit ='))
    s = s[:start] + s[end:]
    s = s[:s.index('    <Panel title="Launch-ramp evidence"')] + '    </>;\n}\n'
    s = s.replace('Lifecycle({ params, openEvidence }', 'Lifecycle({ params }')
    p.write_text(s, encoding='utf-8')
    p = ui / 'src/exports.tsx'
    s = p.read_text(encoding='utf-8')
    s = re.sub(r'^  (?:final_predictions|joint_path_predictions|joint_path_metrics|interval_predictions):.*\n', '', s, flags=re.M)
    p.write_text(s, encoding='utf-8')
    for name in ['pyproject.toml', 'uv.lock', '.python-version']:
        shutil.copyfile(ROOT / name, DEST / name)
    shutil.copyfile(ROOT / 'README.md', DEST / 'README.md')


if __name__ == '__main__':
    main()
