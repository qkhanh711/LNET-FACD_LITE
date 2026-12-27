from pathlib import Path
import pandas as pd,json
p=Path(__file__).resolve().parent
raw=pd.read_csv(p/'raw/figure2_frontier_raw.csv')
t=pd.read_csv(p/'tables/figure2_frontier_target.csv')
cols=['method','n','knob','bytes_norm_mean','bytes_norm_ci95','error_mean','store_norm_mean','target_status']
t[cols].to_csv(p/'comparison.csv',index=False)
summary={'evaluations':len(raw),'seeds':int(raw.seed.nunique()),'methods':int(raw.method.nunique()),'latency_columns':[c for c in raw.columns if 'latency' in c or 'delay' in c],'max_store_over_rate':float(raw.store_over_rate.max()),'all_metrics_finite':bool(raw.select_dtypes('number').notna().all().all())}
(p/'audit.json').write_text(json.dumps(summary,indent=2))
(p/'README.txt').write_text('Original code rerun for R2.C2\nAll 20 original seeds and seven main frontier methods, original parameter grids, 200 agents/500 objects/20 stores/10 relays.\nNo policy or evaluator modifications. Original source hashes and full configuration: manifest.json.\ncomparison.csv: target-risk selection using ORIGINAL aggregation (mean error <= 0.05). Confidence intervals use original 1.96*SE convention.\nNo latency metric exists. price_delay in the optional stress test rescales beta; it does not simulate request-response delay.\ncapacity_violation in the original evaluator is an aggregate traffic-proxy threshold, not a per-link utilization check. drop is hard-coded zero, not an independent feasibility certificate.\nThese runs reproduce legacy behavior, not the corrected single-service controller. They cannot support claims of measured latency reduction. No manuscript or response edits were made for this rerun.\n')
print(json.dumps(summary,indent=2));print(t[cols].to_string(index=False))
