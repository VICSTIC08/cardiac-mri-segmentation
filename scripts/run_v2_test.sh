# The v2 test-set evaluation. Run ONCE, after the protocol in EXPERIMENTS.md was committed:
#     caffeinate -i sh scripts/run_v2_test.sh 2>&1 | tee checkpoints/v2_test_run.log
# Nothing is fitted here: temperatures come from validation (checkpoints/ensemble_calibration.json).
set -e
export PYTHONUNBUFFERED=1
NAMES="row4_dice row4_dice_seed1 row4_dice_seed2"
TEST="--split test --data-dir data/acdc/testing"

uv run python scripts/calibrate_ensemble.py --names $NAMES $TEST
uv run python scripts/evaluate_ensemble.py --names $NAMES $TEST
uv run python scripts/evaluate_ensemble.py --names $NAMES $TEST --postprocess
uv run python scripts/flag_for_review.py --metrics checkpoints/ensemble/test_metrics_postprocessed.csv
uv run python scripts/ood_detection.py --names $NAMES $TEST
