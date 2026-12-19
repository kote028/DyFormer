# Vision pilot

One seed per model. Training rate and batch-four inference rate in images/s. Validation columns give top-1 fractions after 20 and 100 steps. Test covers all 10,000 images.

Run | Val 20 | Val 100 | Test accuracy | Peak norm | Train/s | Infer/s
---|---|---|---|---|---|---
cifar10-ln | 0.1220 | 0.2192 | 0.2216 | 2.0333 | 1520.8875 | 5103.8414
cifar10-rms | 0.1250 | 0.2184 | 0.2171 | 1.9938 | 1448.1101 | 5271.7108
cifar10-dyt | 0.1142 | 0.1928 | 0.1956 | 1.2109 | 1277.8891 | 4962.5560
cifar100-ln | 0.0184 | 0.0230 | 0.0248 | 1.6044 | 1124.4499 | 5147.7006
cifar100-rms | 0.0198 | 0.0260 | 0.0262 | 1.5901 | 1498.1052 | 5348.7530
cifar100-dyt | 0.0162 | 0.0190 | 0.0210 | 0.9158 | 1524.9298 | 5036.9951
