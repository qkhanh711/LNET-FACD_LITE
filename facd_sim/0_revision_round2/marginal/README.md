# Exploratory menu comparison

Run from this folder inside 0_revision_round2 with the existing experiments environment.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    python trial.py
    python analyze.py

The runner skips completed CSVs. Use a new empty network subdirectory for fresh trials. The original files remain unchanged. Files in network use the parent solver's method tag facd. The filename identifies the menu variant, which is also explicit in results.csv. The analysis combines 90 new runs with 50 saved FACD and 20 saved LFU-TTL runs. The five paired seeds, 24-agent Clos generator, binary admission, 30 iterations, five-round menu update, per-object quotas and original source-stress solver limits are unchanged. The search is bounded to 64 nodes and 15 seconds per integer subproblem under source stress. Each retained assignment is checked independently for demand conservation, integrality, budgets, modeled risk and traffic. Optimality is not certified.

MG (marginal) starts each menu rebuild with fresh-service prices. For each candidate copy, the score sums positive per-pair savings over the cheapest route already represented in the menu, subtracts the original preview refresh charge, and divides by object size. Insert the best fitting positive candidate across all relays, update route costs for that object, and repeat. The preview rates remain fixed until the next rebuild. This approximates incremental value before the actual solver reassigns users and refreshes.

MG+Q (quota) is a separate exploratory rule. Under insufficient source capacity it first ranks uncovered objects by workflow-weighted demand times the fractional quota shortfall per byte. Marginal gain breaks ties and determines the hosting relay. It can place first copies with nonpositive preview gains. Once quota priorities are exhausted the rule is MG. Hence both rules coincide when all quotas exceed demand. Neither rule uses outcome data to alter the saved solver.

Rows in summary.csv average five seeds. Service and coverage are shares of total unweighted demand in percent. Served risk is modeled risk conditional on admitted weighted demand. No-refresh counts demand assigned to a cached copy with rate at most 1e-10. Positive service excludes these reads and includes all direct service. It is a diagnostic, not a reoptimized solution. Traffic is normalized against full direct service. LFU-TTL uses multiplier 1 and its own renewal model. Paired changes use the same beta and seed against the original controller. Intervals are pointwise Student t with four degrees of freedom, exploratory, with no multiplicity correction. No comparison establishes superiority on a common risk ceiling or a production trace.
