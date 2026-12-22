# Repository-level record jumps under a bounded-downside assumption

Certified = betting bound on (D+c)/(1+c) > c/(1+c) at delta/2, or mixture product e-value >= 2^(b+1)/delta; delta = 0.05.

       split  n_repo        assumption    c  bits  limit_bits  jumps  consistent_with_data  certified
        lite      12       D_j >= -1.0 1.00     0        7.68     17                  17.0          0
        lite      12       D_j >= -1.0 1.00     8        7.68     17                  17.0          0
        lite      12       D_j >= -0.5 0.50     0       14.70     17                  16.0          0
        lite      12       D_j >= -0.5 0.50     8       14.70     17                  16.0          0
        lite      12      D_j >= -0.25 0.25     0       23.54     17                  12.0          0
        lite      12      D_j >= -0.25 0.25     8       23.54     17                  12.0          0
        lite      12       D_j >= -0.1 0.10     0       37.19     17                   2.0          1
        lite      12       D_j >= -0.1 0.10     8       37.19     17                   2.0          0
        lite      12      D_j >= -0.05 0.05     0       48.39     17                   1.0          0
        lite      12      D_j >= -0.05 0.05     8       48.39     17                   1.0          0
        lite      12 Gaussian (t-test)  NaN     0         NaN     17                   NaN          1
        lite      12 Gaussian (t-test)  NaN     8         NaN     17                   NaN          0
multilingual      41       D_j >= -1.0 1.00     0       36.68      3                   3.0          0
multilingual      41       D_j >= -1.0 1.00     8       36.68      3                   3.0          0
multilingual      41       D_j >= -0.5 0.50     0       60.66      3                   2.0          0
multilingual      41       D_j >= -0.5 0.50     8       60.66      3                   2.0          0
multilingual      41      D_j >= -0.25 0.25     0       90.88      3                   1.0          1
multilingual      41      D_j >= -0.25 0.25     8       90.88      3                   1.0          0
multilingual      41       D_j >= -0.1 0.10     0      137.51      3                   0.0          0
multilingual      41       D_j >= -0.1 0.10     8      137.51      3                   0.0          0
multilingual      41      D_j >= -0.05 0.05     0      175.76      3                   0.0          0
multilingual      41      D_j >= -0.05 0.05     8      175.76      3                   0.0          0
multilingual      41 Gaussian (t-test)  NaN     0         NaN      3                   NaN          1
multilingual      41 Gaussian (t-test)  NaN     8         NaN      3                   NaN          0
    verified      12       D_j >= -1.0 1.00     0        7.68     32                  32.0          0
    verified      12       D_j >= -1.0 1.00     8        7.68     32                  32.0          0
    verified      12       D_j >= -0.5 0.50     0       14.70     32                  29.0          0
    verified      12       D_j >= -0.5 0.50     8       14.70     32                  29.0          0
    verified      12      D_j >= -0.25 0.25     0       23.54     32                  22.0          0
    verified      12      D_j >= -0.25 0.25     8       23.54     32                  22.0          0
    verified      12       D_j >= -0.1 0.10     0       37.19     32                   8.0          1
    verified      12       D_j >= -0.1 0.10     8       37.19     32                   8.0          0
    verified      12      D_j >= -0.05 0.05     0       48.39     32                   2.0          2
    verified      12      D_j >= -0.05 0.05     8       48.39     32                   2.0          1
    verified      12 Gaussian (t-test)  NaN     0         NaN     32                   NaN          2
    verified      12 Gaussian (t-test)  NaN     8         NaN     32                   NaN          0

Verified: min_j D_j over the 32 jumps: median -0.170, max 0.000; jumps with no repository worse: 1
