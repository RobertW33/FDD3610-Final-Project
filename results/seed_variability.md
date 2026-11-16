# Seed variability (mean over the images common to all seeds; std across seed means)

| Task | Target | Method | Model | seeds | images | PSNR | LPIPS(alex) | SSIM |
|---|---|---|---|---|---|---|---|---|
| inpainting | celebahq | DPS | In-domain | 3 | 20 | 29.52 ± 0.01 | 0.059 ± 0.001 | 0.851 ± 0.000 |
| inpainting | celebahq | Ours | CelebA | 3 | 20 | 29.67 ± 0.06 | 0.163 ± 0.003 | 0.829 ± 0.002 |
| inpainting | celebahq | Ours | Bedroom | 3 | 20 | 29.07 ± 0.09 | 0.183 ± 0.003 | 0.816 ± 0.003 |
| inpainting | celebahq | Ours | Church | 3 | 20 | 28.96 ± 0.07 | 0.174 ± 0.001 | 0.813 ± 0.002 |
| inpainting | bedroom | DPS | In-domain | 3 | 20 | 29.16 ± 0.01 | 0.043 ± 0.001 | 0.907 ± 0.000 |
| inpainting | bedroom | Ours | CelebA | 3 | 20 | 27.13 ± 0.02 | 0.165 ± 0.005 | 0.824 ± 0.004 |
| inpainting | bedroom | Ours | Bedroom | 3 | 20 | 28.49 ± 0.05 | 0.126 ± 0.002 | 0.861 ± 0.000 |
| inpainting | bedroom | Ours | Church | 3 | 20 | 28.21 ± 0.06 | 0.130 ± 0.005 | 0.854 ± 0.003 |
| inpainting | church | DPS | In-domain | 3 | 20 | 24.54 ± 0.04 | 0.072 ± 0.008 | 0.815 ± 0.008 |
| inpainting | church | Ours | CelebA | 3 | 20 | 23.69 ± 0.03 | 0.274 ± 0.003 | 0.714 ± 0.003 |
| inpainting | church | Ours | Bedroom | 3 | 20 | 24.27 ± 0.04 | 0.240 ± 0.006 | 0.743 ± 0.003 |
| inpainting | church | Ours | Church | 3 | 20 | 24.64 ± 0.02 | 0.201 ± 0.005 | 0.760 ± 0.004 |
| sr4 | celebahq | DPS | In-domain | 3 | 20 | 28.00 ± 0.04 | 0.095 ± 0.001 | 0.782 ± 0.001 |
| sr4 | celebahq | Ours | CelebA | 3 | 20 | 28.58 ± 0.04 | 0.193 ± 0.002 | 0.791 ± 0.001 |
| sr4 | celebahq | Ours | Bedroom | 3 | 20 | 27.76 ± 0.07 | 0.218 ± 0.001 | 0.774 ± 0.002 |
| sr4 | celebahq | Ours | Church | 3 | 20 | 27.63 ± 0.03 | 0.207 ± 0.006 | 0.770 ± 0.000 |
| sr4 | bedroom | DPS | In-domain | 3 | 20 | 24.99 ± 0.11 | 0.135 ± 0.001 | 0.771 ± 0.002 |
| sr4 | bedroom | Ours | CelebA | 3 | 20 | 24.46 ± 0.04 | 0.289 ± 0.004 | 0.712 ± 0.004 |
| sr4 | bedroom | Ours | Bedroom | 3 | 20 | 25.36 ± 0.03 | 0.214 ± 0.006 | 0.760 ± 0.002 |
| sr4 | bedroom | Ours | Church | 3 | 20 | 24.90 ± 0.05 | 0.241 ± 0.006 | 0.742 ± 0.002 |
| sr4 | church | DPS | In-domain | 3 | 20 | 21.98 ± 0.08 | 0.149 ± 0.001 | 0.648 ± 0.003 |
| sr4 | church | Ours | CelebA | 3 | 20 | 22.27 ± 0.03 | 0.363 ± 0.007 | 0.613 ± 0.001 |
| sr4 | church | Ours | Bedroom | 3 | 20 | 22.49 ± 0.05 | 0.313 ± 0.005 | 0.634 ± 0.003 |
| sr4 | church | Ours | Church | 3 | 20 | 22.78 ± 0.07 | 0.258 ± 0.015 | 0.654 ± 0.002 |
