# Adversarial Attack Results

**Clean test accuracy:** 98.80%

Attack Success Rate (ASR) = fraction of originally-correct test samples that become misclassified.

| Attack | eps=0.1 | eps=0.2 | eps=0.3 |
| --- | --- | --- | --- |
| FGSM | 10.66% | 50.75% | 85.89% |
| I-FGSM | 32.91% | 99.96% | 100.00% |
| PGD | 32.18% | 99.98% | 100.00% |
| MI-FGSM | 17.84% | 91.83% | 99.97% |
