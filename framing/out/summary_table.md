| Distortion level | Method | Attacker knows | PSNR (dB) | SSIM | Framed as B | No longer A | Mean score for B | AUC genuine B vs attacked | Parse L1 to B |
|---|---|---|---|---|---|---|---|---|---|
| reference | clean A (no attack) | – | – | – | 0.5% | 2.0% | 0.003 | 0.998 | 0.0609 |
| reference | genuine B | – | – | – | 95.5% | 99.0% | 0.953 | 0.500 | 0.0602 |
| eps = 1/255 | Gaussian noise (control) | nothing | 49.2 | 0.998 | 0.0% | 3.0% | 0.001 | 0.998 | 0.0611 |
| eps = 1/255 | blind PRNU copy (copy) | images only | 49.2 | 0.999 | 0.0% | 3.0% | 0.004 | 0.998 | 0.0610 |
| eps = 1/255 | FEN-residual copy (swap) | FEN forward queries | 49.2 | 1.000 | 0.0% | 4.0% | 0.004 | 0.998 | 0.0612 |
| eps = 1/255 | mean-colour shift | images only | 49.1 | 1.000 | 1.5% | 4.5% | 0.014 | 0.997 | 0.0607 |
| eps = 1/255 | PGD on own surrogate (transfer) | public recipe + own images | 49.4 | 0.998 | 1.5% | 7.0% | 0.012 | 0.997 | 0.0600 |
| eps = 1/255 | PGD (white-box) | deployed weights | 49.2 | 0.998 | 93.0% | 97.0% | 0.929 | 0.504 | 0.0602 |
| eps = 2/255 | Gaussian noise (control) | nothing | 44.0 | 0.992 | 0.0% | 2.5% | 0.000 | 0.999 | 0.0603 |
| eps = 2/255 | blind PRNU copy (copy) | images only | 44.0 | 0.997 | 0.5% | 4.0% | 0.005 | 0.998 | 0.0615 |
| eps = 2/255 | FEN-residual copy (swap) | FEN forward queries | 44.0 | 0.999 | 0.0% | 4.0% | 0.003 | 0.998 | 0.0609 |
| eps = 2/255 | mean-colour shift | images only | 43.7 | 0.999 | 2.5% | 8.0% | 0.031 | 0.993 | 0.0607 |
| eps = 2/255 | PGD on own surrogate (transfer) | public recipe + own images | 44.3 | 0.994 | 1.0% | 9.5% | 0.009 | 0.996 | 0.0585 |
| eps = 2/255 | PGD (white-box) | deployed weights | 44.0 | 0.994 | 98.0% | 99.5% | 0.982 | 0.388 | 0.0598 |
| eps = 4/255 | Gaussian noise (control) | nothing | 38.9 | 0.976 | 0.0% | 5.5% | 0.000 | 0.999 | 0.0584 |
| eps = 4/255 | blind PRNU copy (copy) | images only | 38.9 | 0.991 | 0.5% | 5.0% | 0.005 | 0.998 | 0.0629 |
| eps = 4/255 | FEN-residual copy (swap) | FEN forward queries | 38.9 | 0.998 | 0.0% | 5.5% | 0.001 | 0.998 | 0.0600 |
| eps = 4/255 | mean-colour shift | images only | 39.1 | 0.999 | 12.0% | 23.0% | 0.124 | 0.978 | 0.0607 |
| eps = 4/255 | PGD on own surrogate (transfer) | public recipe + own images | 39.2 | 0.981 | 0.0% | 25.0% | 0.002 | 0.996 | 0.0573 |
| eps = 4/255 | PGD (white-box) | deployed weights | 38.9 | 0.980 | 100.0% | 100.0% | 0.998 | 0.385 | 0.0589 |
| eps = 8/255 | Gaussian noise (control) | nothing | 33.5 | 0.928 | 0.0% | 11.0% | 0.000 | 0.999 | 0.0556 |
| eps = 8/255 | blind PRNU copy (copy) | images only | 33.5 | 0.972 | 1.0% | 7.0% | 0.009 | 0.998 | 0.0666 |
| eps = 8/255 | FEN-residual copy (copy) | FEN forward queries | 33.5 | 0.993 | 0.0% | 8.0% | 0.001 | 0.998 | 0.0592 |
| eps = 8/255 | mean-colour shift | images only | 33.5 | 0.996 | 54.0% | 68.0% | 0.537 | 0.895 | 0.0601 |
| eps = 8/255 | PGD on own surrogate (transfer) | public recipe + own images | 33.7 | 0.940 | 0.0% | 69.0% | 0.000 | 0.997 | 0.0539 |
| eps = 8/255 | PGD (white-box) | deployed weights | 33.5 | 0.935 | 100.0% | 100.0% | 1.000 | 0.385 | 0.0504 |
