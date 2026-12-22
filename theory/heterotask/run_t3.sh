PY=${PY:-python}
for N in 5 10 20 40 60; do
  for A in 0.05 0.0001953125 0.00000076293945; do
    $PY t3_joint.py $N $A 150 $N &
  done
  wait
done
