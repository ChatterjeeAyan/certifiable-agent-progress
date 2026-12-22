PY=${PY:-python}
for N in 30 40 50 60; do
  for A in 0.05 0.0001953125 0.00000076293945; do
    $PY t1_strata.py $N $A 100 $N > strata_${N}_${A}.tmp &
  done
  wait
done
cat strata_*.tmp > t1_strata.out; rm strata_*.tmp
