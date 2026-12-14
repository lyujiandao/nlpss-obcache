# KL replay analysis: `/home/cc/WorkSpace/cs671/kl_part3_140a431/results/q4b_kl_replay_part3`

32 problems; reference re-sampling exact on 1; all checks passed on 32. Window: 2048 steps after each variant's first eviction. Statistics are averaged within each problem first, then across problems. KL in nats.

## Window means

| variant | KL | NLL increase | top-1 agreement | ms / step |
|---|---:|---:|---:|---:|
| obcache_b512 | 0.0962 | 0.0982 | 0.940 | 36.7 |
| beacon_validated_b512 | 0.0971 | 0.0971 | 0.941 | 41.2 |
| obcache_b1024 | 0.0411 | 0.0403 | 0.966 | 36.7 |
| beacon_validated_b1024 | 0.0412 | 0.0389 | 0.966 | 38.0 |
| full | 0 | 0 | 1 | 16.6 |

## Compensation minus obcache, per problem

| comparison | mean ΔKL | 95% CI | relative | lower / higher | mean Δ(NLL increase) | 95% CI |
|---|---:|---|---:|---|---:|---|
| beacon_validated_b512 - obcache_b512 | +0.00091 | [-0.0005, +0.0024] | +0.9% | 14 / 18 | -0.00111 | [-0.0026, +0.0003] |
| beacon_validated_b1024 - obcache_b1024 | +0.00005 | [-0.0004, +0.0005] | +0.1% | 16 / 16 | -0.00137 | [-0.0020, -0.0008] |

## KL per eviction round

Mean KL in round k (k = 1 is the first eviction period). 'complete' uses only problems long enough to cover every round (the figure); 'all' uses every problem that reaches round k, so later rounds average fewer, longer problems.

- obcache_b512 (period 128), complete (19 problems): 0.0052, 0.0230, 0.0341, 0.0511, 0.0895, 0.0956, 0.0807, 0.0852, 0.1391, 0.1819, 0.2147, 0.1871, 0.2390, 0.2242, 0.2628, 0.1662
- obcache_b512 (period 128), all (problems per round [32, 32, 32, 32, 31, 31, 29, 27, 26, 25, 25, 21, 21, 20, 20, 19]): 0.0063, 0.0238, 0.0359, 0.0565, 0.0830, 0.0812, 0.0728, 0.0795, 0.1265, 0.1630, 0.1851, 0.1733, 0.2206, 0.2149, 0.2513, 0.1662
- beacon_validated_b512 (period 128), complete (19 problems): 0.0053, 0.0213, 0.0327, 0.0511, 0.0879, 0.0974, 0.0831, 0.0826, 0.1326, 0.1816, 0.2176, 0.1813, 0.2472, 0.2238, 0.2828, 0.1690
- beacon_validated_b512 (period 128), all (problems per round [32, 32, 32, 32, 31, 31, 29, 27, 26, 25, 25, 21, 21, 20, 20, 19]): 0.0063, 0.0222, 0.0351, 0.0568, 0.0817, 0.0835, 0.0751, 0.0788, 0.1223, 0.1617, 0.1884, 0.1683, 0.2280, 0.2147, 0.2707, 0.1690
- obcache_b1024 (period 256), complete (15 problems): 0.0101, 0.0226, 0.0303, 0.0529, 0.0883, 0.1390, 0.0671, 0.1222
- obcache_b1024 (period 256), all (problems per round [31, 27, 25, 21, 20, 19, 16, 15]): 0.0080, 0.0213, 0.0334, 0.0594, 0.0843, 0.1122, 0.0649, 0.1222
- beacon_validated_b1024 (period 256), complete (15 problems): 0.0100, 0.0226, 0.0300, 0.0509, 0.0868, 0.1397, 0.0665, 0.1261
- beacon_validated_b1024 (period 256), all (problems per round [31, 27, 25, 21, 20, 19, 16, 15]): 0.0079, 0.0213, 0.0333, 0.0581, 0.0836, 0.1126, 0.0643, 0.1261

## KL vs the method's own outcome

Association only: KL is measured on Full's trajectory, the outcome comes from the method's own sampled run.

| variant | rows | correct: n, mean KL | wrong | truncated | under review | AUC (not correct has higher KL) | 95% CI |
|---|---:|---|---|---|---|---:|---|
| obcache_b512 | 32 | 22, 0.0790 | 1, 0.0546 | 9, 0.1428 | 0 | 0.79 | [+0.60, +0.94] |
| beacon_validated_b512 | 32 | 21, 0.0791 | 0 | 11, 0.1314 | 0 | 0.78 | [+0.60, +0.93] |
| obcache_b1024 | 32 | 26, 0.0363 | 0 | 6, 0.0620 | 0 | 0.83 | [+0.67, +0.96] |
| beacon_validated_b1024 | 32 | 28, 0.0380 | 0 | 4, 0.0636 | 0 | 0.81 | [+0.59, +0.97] |
