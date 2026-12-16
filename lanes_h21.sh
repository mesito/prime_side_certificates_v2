#!/bin/bash
# two lanes for the Section 16 computations (2 cores)
cd "$(dirname "$0")"
( python height21_blocks.py E3 9000 > results/log_h21_blocks_E3.txt 2>&1
  python height21_blocks.py Z21 9000 > results/log_h21_blocks_Z21.txt 2>&1
  python height21_zero_side.py > results/log_h21_zero_side.txt 2>&1
  echo LANE_A_DONE > results/lane_A.done ) &
( python height21_prime.py 0.5 0 2 > results/log_h21_prime_p0.txt 2>&1
  python height21_prime.py 0.5 1 2 > results/log_h21_prime_p1.txt 2>&1
  python height21_closure.py 0.5 2 > results/log_h21_closure.txt 2>&1
  python height21_blocks.py E2 9000 > results/log_h21_blocks_E2.txt 2>&1
  echo LANE_B_DONE > results/lane_B.done ) &
wait
