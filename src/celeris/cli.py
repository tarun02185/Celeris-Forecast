import argparse
import json
import logging
from pathlib import Path

from .contracts import PipelineConfig


def main():
    parser = argparse.ArgumentParser(prog="celeris")
    sub = parser.add_subparsers(dest="command", required=True)
    pipeline = sub.add_parser("pipeline", help="Create and activate an immutable provisional baseline run")
    pipeline.add_argument("--input", type=Path, required=True)
    pipeline.add_argument("--config", type=Path, default=Path("config/pipeline.json"))
    pipeline.add_argument("--output", type=Path, default=Path("outputs"))
    pipeline.add_argument("--backtest", action="store_true", help="Evaluate both baselines at the two frozen development origins")
    pipeline.add_argument("--model-backtest", action="store_true", help="Benchmark nested CPU CatBoost M1 alongside B1/B2; preserve baseline submission")
    validate = sub.add_parser("validate", help="Check active run hashes and submission keys")
    validate.add_argument("--output", type=Path, default=Path("outputs"))
    validate.add_argument("--run-id")
    diagnose = sub.add_parser("diagnose", help="Inspect saved development residuals without refitting or activating a run")
    diagnose.add_argument("--output", type=Path, default=Path("outputs"))
    diagnose.add_argument("--run-id")
    diagnose.add_argument("--input", type=Path, help="Matching source archive to rebuild seasonal, customer, lifecycle and event cohorts")
    detect = sub.add_parser("detect", help="Build an expert anomaly register and driver tables from a saved run; do not activate")
    detect.add_argument("--output", type=Path, default=Path("outputs"))
    detect.add_argument("--run-id")
    feature_benchmark = sub.add_parser("feature-benchmark", help="Compare M1F using an immutable M1 run; do not activate")
    feature_benchmark.add_argument("--input", type=Path, required=True)
    feature_benchmark.add_argument("--output", type=Path, default=Path("outputs"))
    feature_benchmark.add_argument("--run-id")
    challengers = sub.add_parser("challenger-benchmark", help="Run bounded development-only A/B/C challengers; never activate")
    challengers.add_argument("--input", type=Path, required=True)
    challengers.add_argument("--output", type=Path, default=Path("outputs"))
    challengers.add_argument("--run-id", help="Completed M1F source; defaults to protocol source")
    challengers.add_argument("--protocol", type=Path, default=Path("config/challenger_protocol.json"))
    verify_challengers = sub.add_parser("verify-challengers", help="Verify bundle hashes, matched scores and full saved model inference")
    verify_challengers.add_argument("bundle", type=Path)
    objective_audit = sub.add_parser("objective-audit", help="Verify saved development inputs and specialization support without fitting")
    objective_audit.add_argument("--output", type=Path, default=Path("outputs"))
    objective_audit.add_argument("--destination", type=Path, required=True, help="New JSON receipt under outputs/objective_audits")
    objective_freeze = sub.add_parser("freeze-objectives", help="Freeze a clean committed v2 experiment without fitting")
    objective_freeze.add_argument("--output", type=Path, default=Path("outputs"))
    objective_run = sub.add_parser("objective-benchmark", help="Execute a frozen v2 matrix once; no activation or holdout")
    objective_run.add_argument("--output", type=Path, default=Path("outputs"))
    objective_run.add_argument("--freeze", type=Path, required=True)
    objective_verify = sub.add_parser("verify-objectives", help="Independently replay v2 models, populations, metrics and gates")
    objective_verify.add_argument("bundle", type=Path)
    objective_verify.add_argument("--output", type=Path, default=Path("outputs"))
    register_evidence = sub.add_parser("register-experiment", help="Independently verify and register saved comparison evidence for read-only UI access")
    register_evidence.add_argument("kind", choices=["challengers", "objective_experiments"])
    register_evidence.add_argument("bundle_id")
    register_evidence.add_argument("--output", type=Path, default=Path("outputs"))
    intermittent = sub.add_parser("intermittent-benchmark", help="Compare fixed M2 TSB in a separate bundle; do not activate")
    intermittent.add_argument("--input", type=Path, required=True)
    intermittent.add_argument("--output", type=Path, default=Path("outputs"))
    intermittent.add_argument("--run-id")
    intermittent.add_argument("--protocol", type=Path, default=Path("config/intermittent_protocol.json"))
    launch = sub.add_parser("launch-audit", help="Audit origin-local predecessor and launch support without fitting")
    launch.add_argument("--input", type=Path, required=True)
    launch.add_argument("--output", type=Path, default=Path("outputs"))
    launch.add_argument("--run-id")
    launch.add_argument("--protocol", type=Path, default=Path("config/launch_protocol.json"))
    uncertainty = sub.add_parser("uncertainty-audit", help="Audit earlier saved residuals and joint-path support without fitting intervals")
    uncertainty.add_argument("--input", type=Path, required=True)
    uncertainty.add_argument("--output", type=Path, default=Path("outputs"))
    uncertainty.add_argument("--run-id")
    uncertainty.add_argument("--protocol", type=Path, default=Path("config/uncertainty_protocol.json"))
    bank = sub.add_parser("residual-bank", help="Generate fixed earlier B1 forecasts and cutoff-vintage residuals without fitting intervals")
    bank.add_argument("--input", type=Path, required=True)
    bank.add_argument("--output", type=Path, default=Path("outputs"))
    bank.add_argument("--run-id")
    bank.add_argument("--protocol", type=Path, default=Path("config/residual_bank_protocol.json"))
    reconciliation = sub.add_parser("reconcile", help="Save coherent bottom-up point totals without changing forecasts or activation")
    reconciliation.add_argument("--output", type=Path, default=Path("outputs"))
    reconciliation.add_argument("--run-id")
    intervals = sub.add_parser("interval-benchmark", help="Evaluate the fixed B1 marginal interval candidate without activation")
    intervals.add_argument("--output", type=Path, default=Path("outputs"))
    intervals.add_argument("--run-id")
    intervals.add_argument("--bank-id", required=True)
    intervals.add_argument("--protocol", type=Path, default=Path("config/interval_protocol.json"))
    paths = sub.add_parser('joint-path-benchmark', help='Evaluate fixed B1 whole residual paths on development folds; never activate')
    paths.add_argument('--output', type=Path, default=Path('outputs'))
    paths.add_argument('--run-id')
    paths.add_argument('--bank-id', required=True)
    paths.add_argument('--protocol', type=Path, default=Path('config/joint_path_protocol.json'))
    events = sub.add_parser('event-calendar', help='Save scoped forecast event availability without fitting or applying effects')
    events.add_argument('--output', type=Path, default=Path('outputs'))
    events.add_argument('--run-id')
    package = sub.add_parser('package-run', help='Package committed source and one saved run as a provisional checkpoint')
    package.add_argument('--output', type=Path, default=Path('outputs'))
    package.add_argument('--run-id')
    package.add_argument('--source', type=Path, default=Path('.'), help='Clean repository root')
    package.add_argument('--destination', type=Path, required=True, help='New ZIP path; never overwritten')
    package.add_argument('--evidence', action='append', default=[], metavar='KIND/ID',
                         help='Include an exact saved evidence bundle; repeat to select more. Required banks are included automatically.')
    verify_package = sub.add_parser('verify-package', help='Check all package hashes and the saved submission contract')
    verify_package.add_argument('package', type=Path)
    restore_package = sub.add_parser('restore-package', help='Verify and restore a provisional package into a new directory')
    restore_package.add_argument('package', type=Path)
    restore_package.add_argument('--destination', type=Path, required=True)
    for name, help_text in [('freeze-final-policy', 'Verify development evidence and freeze the committed B2 point policy'),
                            ('evaluate-final', 'Score the frozen holdout once; repeated calls only verify saved results'),
                            ('refit-final', 'Publish an inactive as-of B2 refit after the frozen evaluation')]:
        command = sub.add_parser(name, help=help_text)
        command.add_argument('--output', type=Path, default=Path('outputs'))
        command.add_argument('--policy', type=Path, default=Path('config/final_policy.json'))
        if name != 'freeze-final-policy':
            command.add_argument('--input', type=Path, required=True)
    freeze_production = sub.add_parser('freeze-production', help='Freeze an explicitly approved production refit policy')
    freeze_production.add_argument('--output', type=Path, default=Path('outputs'))
    freeze_production.add_argument('--approval', type=Path, required=True)
    production = sub.add_parser('refit-production', help='Fit the approved fixed Tweedie recipe once, without scoring or activation')
    production.add_argument('--output', type=Path, default=Path('outputs'))
    production.add_argument('--input', type=Path, required=True)
    production.add_argument('--freeze', type=Path, required=True)
    replay = sub.add_parser('verify-production', help='Replay the saved production model and full submission')
    replay.add_argument('--output', type=Path, default=Path('outputs'))
    replay.add_argument('--run-id', required=True)
    stage = sub.add_parser('stage-release', help='Prepare a reviewable production release directory without creating a ZIP')
    stage.add_argument('--output', type=Path, default=Path('outputs'))
    stage.add_argument('--source', type=Path, default=Path('.'))
    stage.add_argument('--destination', type=Path, required=True)
    stage.add_argument('--run-id', required=True)
    stage.add_argument('--runbook', type=Path, required=True)
    stage.add_argument('--comparison-run', action='append', default=[])
    stage.add_argument('--evidence', action='append', default=[], metavar='anomalies/ID')
    verify_release = sub.add_parser('verify-release', help='Verify a staged production release and replay its model')
    verify_release.add_argument('directory', type=Path)
    package_release = sub.add_parser('package-release', help='Create a new ZIP from a reviewed production release')
    package_release.add_argument('staging', type=Path)
    package_release.add_argument('--destination', type=Path, required=True)
    verify_release_archive = sub.add_parser('verify-release-archive', help='Verify all production archive contents and model replay')
    verify_release_archive.add_argument('package', type=Path)
    restore_release = sub.add_parser('restore-release', help='Verify and restore a production release into a new directory')
    restore_release.add_argument('package', type=Path)
    restore_release.add_argument('--destination', type=Path, required=True)
    serve = sub.add_parser("serve", help="Start local analytics and isolated planning jobs")
    serve.add_argument("--output", type=Path, default=Path("outputs"))
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--ui", type=Path, help="Serve a built local UI, for example ui/dist")
    args = parser.parse_args()
    if args.command == "pipeline":
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        from .pipeline import run_pipeline
        config = PipelineConfig.model_validate_json(args.config.read_text(encoding="utf-8"))
        if args.backtest:
            config = config.model_copy(update={"evaluate_baselines": True})
        if args.model_backtest:
            config = config.model_copy(update={"evaluate_baselines": True, "evaluate_m1": True})
        path, report = run_pipeline(args.input, args.output, config)
        print(json.dumps({"run_path": str(path), "forecast_rows": report["forecast_rows"],
                          "eligible_targets": report["eligible_targets"]}, indent=2))
    elif args.command == "validate":
        from .pipeline import validate_run
        print(json.dumps(validate_run(args.output, args.run_id), indent=2))
    elif args.command == "diagnose":
        from .diagnostics import diagnose_run
        print(json.dumps({"diagnostics_path": str(diagnose_run(args.output, args.run_id, args.input))}, indent=2))
    elif args.command == "detect":
        from .detectors import detect_run
        print(json.dumps({"detection_path": str(detect_run(args.output, args.run_id))}, indent=2))
    elif args.command == "feature-benchmark":
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        from .feature_benchmark import benchmark_features
        print(json.dumps({"run_path": str(benchmark_features(args.input, args.output, args.run_id))}, indent=2))
    elif args.command == "verify-challengers":
        from .challenger_review import verify_challengers
        print(json.dumps(verify_challengers(args.bundle), indent=2))
    elif args.command == "objective-audit":
        from .objective_preflight import audit_objective_inputs
        print(json.dumps({"audit_path": str(audit_objective_inputs(args.output, args.destination))}, indent=2))
    elif args.command == "freeze-objectives":
        from .objective_protocol import freeze_objectives
        print(json.dumps({"freeze_path": str(freeze_objectives(args.output))}, indent=2))
    elif args.command == "register-experiment":
        from .experiment_evidence import register_experiment
        print(json.dumps({"receipt_path": str(register_experiment(args.output, args.kind, args.bundle_id))}, indent=2))
    elif args.command == "objective-benchmark":
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        from .objective_benchmark import benchmark_objectives
        print(json.dumps({"bundle_path": str(benchmark_objectives(args.output, args.freeze))}, indent=2))
    elif args.command == "verify-objectives":
        from .objective_review import verify_objectives
        print(json.dumps(verify_objectives(args.bundle, args.output), indent=2))
    elif args.command == "challenger-benchmark":
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        from .challengers import benchmark_challengers
        print(json.dumps({"challenger_path": str(benchmark_challengers(args.input, args.output, args.run_id, args.protocol))}, indent=2))
    elif args.command == "intermittent-benchmark":
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        from .intermittent import benchmark_intermittent
        print(json.dumps({"benchmark_path": str(benchmark_intermittent(args.input, args.output, args.run_id, args.protocol))}, indent=2))
    elif args.command == "launch-audit":
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        from .launch import audit_launches
        print(json.dumps({"audit_path": str(audit_launches(args.input, args.output, args.run_id, args.protocol))}, indent=2))
    elif args.command == "uncertainty-audit":
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        from .uncertainty import audit_uncertainty
        print(json.dumps({"audit_path": str(audit_uncertainty(args.input, args.output, args.run_id, args.protocol))}, indent=2))
    elif args.command == "residual-bank":
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        from .residual_bank import build_residual_bank
        print(json.dumps({"bank_path": str(build_residual_bank(args.input, args.output, args.run_id, args.protocol))}, indent=2))
    elif args.command == "reconcile":
        from .reconciliation import reconcile_run
        print(json.dumps({"reconciliation_path": str(reconcile_run(args.output, args.run_id))}, indent=2))
    elif args.command == "interval-benchmark":
        from .intervals import benchmark_intervals
        print(json.dumps({"comparison_path": str(benchmark_intervals(args.output, args.bank_id, args.run_id, args.protocol))}, indent=2))
    elif args.command == 'event-calendar':
        from .event_calendar import build_event_calendar
        print(json.dumps({'event_calendar_path': str(build_event_calendar(args.output, args.run_id))}, indent=2))
    elif args.command == 'joint-path-benchmark':
        from .joint_paths import benchmark_paths
        print(json.dumps({'comparison_path': str(benchmark_paths(args.output, args.bank_id, args.run_id, args.protocol))}, indent=2))
    elif args.command == 'freeze-final-policy':
        from .finalization import freeze_policy
        print(json.dumps({'freeze_path': str(freeze_policy(args.output, args.policy))}, indent=2))
    elif args.command in {'evaluate-final', 'refit-final'}:
        from .finalization import evaluate_final, refit_final
        operation = evaluate_final if args.command == 'evaluate-final' else refit_final
        print(json.dumps({'result_path': str(operation(args.input, args.output, args.policy))}, indent=2))
    elif args.command == 'freeze-production':
        from .production import freeze_production
        print(json.dumps({'freeze_path': str(freeze_production(args.output, args.approval))}, indent=2))
    elif args.command == 'refit-production':
        logging.basicConfig(level=logging.INFO, format='%(message)s')
        from .production import refit_production
        print(json.dumps({'run_path': str(refit_production(args.input, args.output, args.freeze))}, indent=2))
    elif args.command == 'verify-production':
        from .production import verify_production
        print(json.dumps(verify_production(args.output, args.run_id), indent=2))
    elif args.command == 'package-run':
        from .release import package_run
        print(json.dumps(package_run(args.output, args.destination, args.source, args.run_id, evidence=args.evidence), indent=2))
    elif args.command == 'stage-release':
        from .production_release import stage_release
        print(json.dumps(stage_release(args.output, args.destination, args.source, args.run_id, args.runbook,
            comparison_runs=args.comparison_run, analytical_evidence=args.evidence), indent=2))
    elif args.command == 'verify-release':
        from .production_release import verify_release
        print(json.dumps(verify_release(args.directory), indent=2))
    elif args.command == 'package-release':
        from .production_release import package_release
        print(json.dumps(package_release(args.staging, args.destination), indent=2))
    elif args.command == 'verify-release-archive':
        from .production_release import verify_release_archive
        print(json.dumps(verify_release_archive(args.package), indent=2))
    elif args.command == 'restore-release':
        from .production_release import restore_release
        print(json.dumps(restore_release(args.package, args.destination), indent=2))
    elif args.command == 'verify-package':
        from .release import verify_package
        print(json.dumps(verify_package(args.package), indent=2))
    elif args.command == 'restore-package':
        from .release import restore_package
        print(json.dumps(restore_package(args.package, args.destination), indent=2))
    else:
        import uvicorn
        from .api import create_app
        uvicorn.run(create_app(args.output, args.ui), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
