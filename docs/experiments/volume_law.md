# Trial-count law: runs and fit (output of scripts/fit_volume_law.py)

```
G-k1-f1o7-s1     users= 1 volume= 0.143  metric=1.47
V-k1-frac7       users= 1 volume= 0.143  metric=1.35
G-k1-f1o2-s0     users= 1 volume= 0.500  metric=1.76
G-k1-f1o2-s1     users= 1 volume= 0.500  metric=1.89
S-k1             users= 1 volume= 1.000  metric=2.34
V-eq-k2          users= 2 volume= 1.000  metric=2.62
S-k2             users= 2 volume= 2.000  metric=3.59
G-k3-f1o21-s0    users= 3 volume= 0.143  metric=1.29
G-k3-f1o21-s1    users= 3 volume= 0.143  metric=1.34
G-k3-f1o6-s0     users= 3 volume= 0.500  metric=2.14
G-k3-f1o6-s1     users= 3 volume= 0.500  metric=2.07
G-k3-f1o3-s0     users= 3 volume= 1.000  metric=2.68
G-k3-f1o3-s1     users= 3 volume= 1.000  metric=2.75
G-k3-f2o3-s0     users= 3 volume= 2.000  metric=3.22
G-k3-f1o1-s0     users= 3 volume= 3.000  metric=3.93
V-eq-k4          users= 4 volume= 1.000  metric=2.52
S-k4             users= 4 volume= 4.000  metric=4.40
G-k7-f1o49-s0    users= 7 volume= 0.143  metric=1.40
G-k7-f1o49-s1    users= 7 volume= 0.143  metric=1.48
G-k7-f1o14-s0    users= 7 volume= 0.500  metric=2.17
G-k7-f1o14-s1    users= 7 volume= 0.500  metric=1.99
V-eq-k7-s1       users= 7 volume= 1.000  metric=2.47
V-eq-k7          users= 7 volume= 1.000  metric=2.30
V-img-k7         users= 7 volume= 1.000  metric=2.57
G-k7-f2o7-s0     users= 7 volume= 2.000  metric=3.29
G-k7-f4o7-s0     users= 7 volume= 4.000  metric=4.48
baseline_s0      users= 7 volume= 7.000  metric=4.98
baseline_s1      users= 7 volume= 7.000  metric=5.09

acc = 2.71 + 0.61 [0.52, 0.70] * log2(trials) + 0.06 [-0.08, 0.19] * log2(users)   (n=28, rmse 0.30)
quadratic term in log2(trials): +0.087 (positive = accelerating)
```
