| Run | Accuracy | Penalty | Lookup | Armenian | Wrong but confident | Handles unanswerable | Cites right clause | Grounded (judge) | Invented citations | p50 / p95 latency | Cost per 100 Qs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `claude-cli-haiku__none` | 0% | 0% | 0% | 0% | 3% | 100% | – | – | 0% | 2.8s / 4.3s | $0.12 |
| `claude-cli-sonnet__none` | 10% | 14% | 0% | 13% | 52% | 100% | 0% | 0% | 0% | 4.9s / 7.0s | $2.33 |
| `claude-cli-haiku__bm25-k8` | 73% | 83% | 82% | 37% | 6% | 100% | 88% | 90% | 0% | 2.3s / 4.7s | $0.15 |
| `claude-cli-haiku__dense-k8` | 75% | 96% | 95% | 0% | 1% | 100% | 100% | 90% | 0% | 2.4s / 4.3s | $0.15 |
| `claude-cli-haiku__hybrid-k8` | 82% | 97% | 95% | 30% | 3% | 100% | 96% | 90% | 0% | 2.4s / 4.7s | $0.15 |
| `claude-cli-haiku__hybrid-bi-k8-translate` | 96% | 97% | 95% | 97% | 1% | 100% | 100% | 91% | 0% | 2.5s / 5.5s | $0.07 |
| `claude-cli-sonnet__hybrid-bi-k8-translate` | 95% | 97% | 98% | 87% | 2% | 100% | 99% | 87% | 0% | 1.8s / 3.7s | $3.05 |
