# Résultats NightVision Gen

## Qualité de restauration (LOL-v2 Real, 100 paires de test)

| Méthode | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Saturation ↓ | Énergie HF | s/image ↓ |
|---|---|---|---|---|---|---|
| clahe | 11.54 | 0.423 | 0.424 | 0.004 | 0.0122 | 0.010 |
| gamma_0.4 | **18.75** | 0.658 | 0.319 | 0.160 | 0.0169 | 0.002 |
| model_a_ddim50 | 16.26 | 0.768 | 0.247 | 0.004 | 0.0143 | 5.909 |
| model_a_expo_ddim50 | 17.44 | 0.798 | 0.261 | 0.003 | 0.0141 | 5.229 |
| model_b_ddim50 | 16.86 | 0.534 | 0.329 | 0.003 | 0.0244 | 5.167 |
| model_b_expo_ddim50 | 17.02 | 0.798 | 0.266 | 0.002 | 0.0135 | 5.966 |
| model_c_ddim50 | 16.03 | 0.781 | 0.247 | 0.008 | 0.0152 | 5.132 |
| model_c_expo3_ddim50 | 16.45 | 0.776 | 0.254 | 0.022 | 0.0164 | 5.228 |
| model_c_expo_aug_ddim50 | 16.58 | 0.771 | 0.271 | 0.003 | 0.0149 | 5.221 |
| model_c_expo_ddim50 | 17.01 | 0.784 | **0.236** | 0.005 | 0.0170 | 5.259 |
| model_c_expo_ddim50_x4 | 17.54 | **0.815** | 0.258 | **0.000** | 0.0152 | 25.960 |
| sombre | 9.72 | 0.199 | 0.519 | 0.313 | 0.0057 | **0.001** |

## Utilité pour la détection (ExDark, sous-ensemble stratifié)

| Méthode | mAP@0,5 ↑ | Rappel ↑ | NIQE ↓ | Saturation ↓ | s/image ↓ |
|---|---|---|---|---|---|
| clahe | **0.628** | **0.809** | **4.34** | 0.031 | 0.016 |
| gamma_0.4 | 0.570 | 0.760 | 4.35 | 0.178 | 0.002 |
| model_a_ddim50 | 0.382 | 0.566 | 5.04 | **0.026** | 7.955 |
| model_b_ddim50 | 0.391 | 0.580 | 5.29 | 0.028 | 8.831 |
| model_c_ddim50 | 0.432 | 0.629 | 4.73 | 0.027 | 8.800 |
| model_c_expo_ddim50 | 0.408 | 0.604 | 5.25 | 0.057 | 7.911 |
| sombre | 0.627 | 0.804 | 4.92 | 0.299 | **0.002** |

### Écart par rapport à l'image sombre

| Méthode | Δ mAP@0,5 | Δ Rappel |
|---|---|---|
| clahe | +0.001 | +0.004 |
| gamma_0.4 | -0.057 | -0.045 |
| model_a_ddim50 | -0.245 | -0.239 |
| model_b_ddim50 | -0.236 | -0.224 |
| model_c_ddim50 | -0.195 | -0.175 |
| model_c_expo_ddim50 | -0.219 | -0.200 |

### mAP par type d'éclairage (analyse des échecs)

| Groupe | n | clahe | gamma_0.4 | model_a_ddim50 | model_b_ddim50 | model_c_ddim50 | model_c_expo_ddim50 | sombre |
|---|---|---|---|---|---|---|---|---|
| Ambient | 245 | 0.698 | 0.626 | 0.483 | 0.518 | 0.518 | 0.462 | 0.685 |
| Low | 40 | 0.635 | 0.504 | 0.421 | 0.495 | 0.444 | 0.408 | 0.508 |
| Object | 73 | 0.651 | 0.644 | 0.450 | 0.463 | 0.499 | 0.478 | 0.687 |
| Screen | 31 | 0.712 | 0.655 | 0.344 | 0.381 | 0.474 | 0.356 | 0.669 |
| Shadow | 12 | 0.801 | 0.821 | 0.578 | 0.402 | 0.611 | 0.567 | 0.768 |
| Single | 107 | 0.666 | 0.633 | 0.452 | 0.463 | 0.463 | 0.461 | 0.656 |
| Strong | 273 | 0.560 | 0.521 | 0.322 | 0.310 | 0.352 | 0.344 | 0.549 |
| Twilight | 50 | 0.808 | 0.552 | 0.502 | 0.542 | 0.608 | 0.362 | 0.798 |
| Weak | 112 | 0.629 | 0.547 | 0.395 | 0.416 | 0.464 | 0.451 | 0.642 |
| Window | 57 | 0.716 | 0.613 | 0.144 | 0.200 | 0.328 | 0.315 | 0.678 |

### mAP selon la scène (décalage de domaine LOL intérieur → ExDark)

| Groupe | n | clahe | gamma_0.4 | model_a_ddim50 | model_b_ddim50 | model_c_ddim50 | model_c_expo_ddim50 | sombre |
|---|---|---|---|---|---|---|---|---|
| extérieur | 599 | 0.633 | 0.574 | 0.385 | 0.374 | 0.436 | 0.401 | 0.638 |
| intérieur | 401 | 0.667 | 0.591 | 0.381 | 0.416 | 0.435 | 0.410 | 0.685 |
