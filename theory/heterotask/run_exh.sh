PY=${PY:-python}
for N in 6 8 10 12 14 16 18 20 22 24; do
  for A in 0.25 0.1 0.05 0.02 0.01 0.005 0.001 0.0001953125; do
    $PY t1_exhaustive.py $N $A 31 0.5
  done
done
for N in 28 32; do for A in 0.05 0.01 0.0001953125 0.00000076293945; do $PY t1_exhaustive.py $N $A 21 0.5; done; done
for A in 0.05 0.0001953125 0.00000076293945; do $PY t1_exhaustive.py 40 $A 15 0.5; done
