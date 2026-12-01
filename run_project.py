"""Run the complete workflow locally. Example: python run_project.py --mode full."""
import argparse
import os

# Set native math limits before importing numerical packages.
for variable in ["OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[variable] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "4")

from threadpoolctl import threadpool_limits

from src.data_utils import ROOT, SEED, ingest, write_json
from src.evaluation import eda
from src.analysis_outputs import model_demos, preprocessing_demos
from src.unsupervised import association, clustering
from src.train import fit_final, options, run_task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xlsx", help="Path to the original training workbook (first run)")
    parser.add_argument("--mode", choices=["quick", "full"], default="quick", type=str.lower)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be positive.")
    config = options(args.mode, args.workers)
    tables, plots, checkpoints = [ROOT / "results" / folder / args.mode
                                  for folder in ["tables", "plots", "checkpoints"]]
    for path in [tables, plots, checkpoints]:
        path.mkdir(parents=True, exist_ok=True)
    write_json(tables / "execution_config.json", config)
    print(config, flush=True)
    data, audit = ingest(args.xlsx)
    train = data.loc[~data["_test"]]
    if args.mode == "quick":
        # QUICK evaluates only on a development holdout drawn from training groups.
        probe = train.sample(min(8000, len(train) // 5), random_state=SEED + 2)
        held_groups = probe["_group"].unique()
        test = train.loc[train["_group"].isin(held_groups)]
        train = train.loc[~train["_group"].isin(held_groups)]
    else:
        test = data.loc[data["_test"]]
    with threadpool_limits(limits=1, user_api="blas"), threadpool_limits(
            limits=config["workers"], user_api="openmp"):
        if not (checkpoints / "eda_complete.json").exists():
            eda(train, audit, tables, plots)
            write_json(checkpoints / "eda_complete.json", {"rows": len(train)})
        if not (checkpoints / "preprocessing_complete.json").exists():
            preprocessing_demos(train, config, tables, plots)
            write_json(checkpoints / "preprocessing_complete.json", {"rows": len(train)})
        specs = {task: run_task(train, task, audit["grouped_split"], config,
                                 (tables, plots, checkpoints))
                 for task in ["regression", "classification"]}
        write_json(checkpoints / "locked_model_specifications.json", specs)
        fit_final(train, test, specs, config, tables, plots)
        for name, demo in [("clustering", clustering), ("association", association),
                           ("interpretation", model_demos)]:
            marker = checkpoints / f"{name}_complete.json"
            if not marker.exists():
                print(f"{args.mode} {name}", flush=True)
                demo(train, config, tables, plots)
                write_json(marker, {"rows_available": len(train)})


if __name__ == "__main__":
    main()
