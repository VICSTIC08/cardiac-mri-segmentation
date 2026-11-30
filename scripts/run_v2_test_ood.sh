# Step 5 of scripts/run_v2_test.sh on its own (out-of-distribution detection on the test set).
# On 29 Nov 2026 the first attempt ran out of memory on an 8 GB laptop at patient 27 of 50
# and printed no results. The step was restarted with this script: same settings, and the
# only code change is that GPU memory is released after every scan.
#     caffeinate -i sh scripts/run_v2_test_ood.sh 2>&1 | tee checkpoints/v2_test_run_ood.log
set -e
export PYTHONUNBUFFERED=1
NAMES="row4_dice row4_dice_seed1 row4_dice_seed2"
TEST="--split test --data-dir data/acdc/testing"

uv run python scripts/ood_detection.py --names $NAMES $TEST
