#!/bin/bash
# Runs all checks and writes the outputs to logs/. Total run time below one minute.
mkdir -p logs
status=0
for s in single_field two_fields fermions sbe_residual appendixC; do
    echo "running $s.py"
    python3 $s.py > logs/$s.log 2>&1 || status=1
    tail -1 logs/$s.log
done

echo "FAIL lines in logs:"; grep "^FAIL" logs/*.log || echo "none"
exit $status
