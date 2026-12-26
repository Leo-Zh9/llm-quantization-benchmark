import argparse
from . import audit, data, report, run
from .config import load_model


def main():
    ap = argparse.ArgumentParser(prog="qrc", description="GGUF quantization report card")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch-data", help="freeze the benchmark subsets into data/")
    for name in ("quality", "speed", "all"):
        p = sub.add_parser(name)
        p.add_argument("model", help="models/<slug>.yaml or just <slug>")
        p.add_argument("--quants", nargs="*")
        p.add_argument("--force", action="store_true")
        p.add_argument("--no-report", action="store_true", help="skip report generation (parallel workers)")
        p.add_argument("--cleanup", action="store_true", help="delete each GGUF once it's measured")
        if name != "speed":
            p.add_argument("--suites", nargs="*")
            p.add_argument("--limit", type=int, help="first N items per suite (smoke tests)")
            p.add_argument("--chunks", type=int, default=run.KLD_CHUNKS)
    p = sub.add_parser("audit", help="check all quant results against frozen inputs without loading models")
    p.add_argument("model")
    p.add_argument("--full-offload", action="store_true")
    p = sub.add_parser("ingest", help="unpack a results zip from Kaggle into results/")
    p.add_argument("zip")
    sub.add_parser("report", help="regenerate README.md and reports/*.md from results/")
    a = ap.parse_args()

    if a.cmd == "fetch-data":
        data.fetch()
    elif a.cmd == "report":
        report.build()
    elif a.cmd == "audit":
        audit.validate(load_model(a.model), full_offload=a.full_offload)
    elif a.cmd == "ingest":
        audit.ingest(a.zip)
        report.build()
    else:
        m = load_model(a.model)
        # speed first: it takes minutes and fails fast if a quant doesn't load
        if a.cmd in ("speed", "all"):
            run.speed(m, a.quants, a.force, a.cleanup and a.cmd == "speed")
        if a.cmd in ("quality", "all"):
            run.quality(m, a.quants, a.suites, a.force, a.cleanup, a.limit, a.chunks)
        if not a.no_report:
            report.build()


if __name__ == "__main__":
    main()
