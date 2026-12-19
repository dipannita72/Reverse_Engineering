| Distortion level | Method | Attacker knows | PSNR (dB) | SSIM | Framed as B | No longer A | Mean score for B | AUC genuine B vs attacked | Parse L1 to B |
|---|---|---|---|---|---|---|---|---|---|
| reference | clean A (no attack) | – | – | – | 2.0% | 18.5% | 0.058 | 0.969 | 0.0609 |
| reference | genuine B | – | – | – | 73.5% | 98.0% | 0.873 | 0.500 | 0.0602 |
| eps = 1/255 | Gaussian noise (control) | nothing | 49.3 | 0.998 | 1.5% | 18.5% | 0.045 | 0.972 | 0.0610 |
| eps = 1/255 | blind PRNU copy (swap) | images only | 49.3 | 0.999 | 3.0% | 22.0% | 0.066 | 0.965 | 0.0612 |
| eps = 1/255 | FEN-residual copy (swap) | FEN forward queries | 49.3 | 1.000 | 2.0% | 21.5% | 0.065 | 0.966 | 0.0610 |
| eps = 1/255 | mean-colour shift | images only | 49.1 | 1.000 | 2.0% | 18.5% | 0.060 | 0.969 | 0.0607 |
| eps = 1/255 | PGD on own surrogate (transfer) | public recipe + own images | 48.8 | 0.998 | 7.0% | 28.5% | 0.162 | 0.933 | 0.0599 |
| eps = 1/255 | PGD (white-box) | deployed weights | 49.3 | 0.998 | 98.5% | 99.5% | 0.986 | 0.163 | 0.0592 |
| eps = 2/255 | Gaussian noise (control) | nothing | 44.2 | 0.993 | 1.0% | 17.5% | 0.038 | 0.978 | 0.0604 |
| eps = 2/255 | blind PRNU copy (swap) | images only | 44.2 | 0.995 | 3.0% | 27.0% | 0.076 | 0.958 | 0.0619 |
| eps = 2/255 | FEN-residual copy (copy) | FEN forward queries | 44.2 | 0.999 | 2.5% | 22.0% | 0.066 | 0.965 | 0.0609 |
| eps = 2/255 | mean-colour shift | images only | 44.5 | 1.000 | 2.0% | 18.0% | 0.058 | 0.969 | 0.0608 |
| eps = 2/255 | PGD on own surrogate (transfer) | public recipe + own images | 43.5 | 0.993 | 14.5% | 38.0% | 0.258 | 0.893 | 0.0597 |
| eps = 2/255 | PGD (white-box) | deployed weights | 44.2 | 0.993 | 100.0% | 100.0% | 1.000 | 0.150 | 0.0581 |
| eps = 4/255 | Gaussian noise (control) | nothing | 39.0 | 0.977 | 0.0% | 19.5% | 0.004 | 0.988 | 0.0583 |
| eps = 4/255 | blind PRNU copy (copy) | images only | 39.0 | 0.991 | 3.0% | 20.5% | 0.076 | 0.961 | 0.0629 |
| eps = 4/255 | FEN-residual copy (copy) | FEN forward queries | 39.0 | 0.998 | 2.5% | 24.5% | 0.075 | 0.962 | 0.0607 |
| eps = 4/255 | mean-colour shift | images only | 39.1 | 0.999 | 2.0% | 18.5% | 0.058 | 0.969 | 0.0607 |
| eps = 4/255 | PGD on own surrogate (transfer) | public recipe + own images | 38.4 | 0.978 | 22.5% | 56.0% | 0.366 | 0.845 | 0.0604 |
| eps = 4/255 | PGD (white-box) | deployed weights | 39.0 | 0.979 | 99.0% | 100.0% | 1.000 | 0.157 | 0.0598 |
| eps = 8/255 | Gaussian noise (control) | nothing | 33.5 | 0.927 | 0.0% | 30.5% | 0.002 | 0.991 | 0.0557 |
| eps = 8/255 | blind PRNU copy (copy) | images only | 33.5 | 0.972 | 4.0% | 26.0% | 0.105 | 0.953 | 0.0666 |
| eps = 8/255 | FEN-residual copy (copy) | FEN forward queries | 33.5 | 0.994 | 3.5% | 30.0% | 0.112 | 0.951 | 0.0608 |
| eps = 8/255 | mean-colour shift | images only | 33.5 | 0.996 | 2.0% | 20.0% | 0.056 | 0.969 | 0.0601 |
| eps = 8/255 | PGD on own surrogate (transfer) | public recipe + own images | 33.2 | 0.933 | 25.5% | 68.5% | 0.462 | 0.805 | 0.0592 |
| eps = 8/255 | PGD (white-box) | deployed weights | 33.5 | 0.934 | 99.5% | 100.0% | 1.000 | 0.155 | 0.0538 |
