PY=${PY:-python}
for N in 6 8 10; do for T in 0.2 0.35 0.65 0.8; do for A in 0.05 0.01; do $PY t2_theta0.py $N $A $T & done; done; wait; done
