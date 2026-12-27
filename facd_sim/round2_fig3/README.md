# Fig. 3 | Round 2

The two facd_exp PDF files are separate manuscript panels. Fig3_corrected combines them. The submitted manuscript and figures were left untouched.

## Reproduction

Run `./run2nd.sh` from `facd_sim/` to generate the reference inputs, compile the solver and reproduce the plots.

## Methods

20 paired seeds, 7 mesh sizes and 3 Zipf exponents. All methods use the same config.yml Euclidean generator. This measures traffic under a modeled freshness risk. No routed link budgets or latency are modeled. Choose each method's minimum mean cost with mean risk at most 0.05 across all seeds and no drops. Error bars use 1.96 times the across-seed standard error at the selected setting and exclude tuning uncertainty. Savings use seed-mean costs and the best eligible LFU-TTL, LFU-Periodic, Age-WF or PopMenu-WF point separately at each size and exponent.

The FACD family uses the normalized beta grid in new_r2c2_main. Age-WF uses the legacy raw grid. LFU uses its configured tau or xi grid. The parameter column records the respective grid value. The corrected controller is specialized to Euclidean workloads in corrected.py with batched heterogeneous bisection, binary decisions, pre-repair prices, menu updates every five rounds and up to 30 iterations. A stationary state at zero prices can terminate early. At fixed refresh, independent per-pair minima are globally feasible whenever all source budgets pass. Otherwise the original single-service solver handles coupled constraints. The reference_check file compares all 300 default FACD points against the archived MILP implementation. The maximum absolute objective difference is below 6.6e-7. Results are numerically close but not identical.

NoDAG uses unit weights throughout optimization and true weights for scoring. PopMenu and RandomMenu use the corrected solver's fixed menu rules. NoWF uses the corrected initial FACD menu and periodic refresh at xi times mutation rate with the original cap, single assignment and proportional source repair. Static-u is the xi=1 subset. NoWF selects xi=1, so the bars coincide. NoRelay uses the exact normalized all-direct reference. The 28,520 rows include these shared and analytic entries. Results support no material cost benefit from DAG weighting at the default setting. Savings are negative in four small-mesh settings.
