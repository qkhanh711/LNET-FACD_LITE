"""Write numerical summaries without modifying the review documents."""
from pathlib import Path
import json,re,shutil
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

ROOT=Path(__file__).resolve().parents[1]
NAMES={'facd':'FACD-Lite','popularity':'Popularity menu','none':'Direct only','nodag':'Unweighted trials'}

def ci(x):
    a=np.array(x,float);return float(a.mean()),float(student_t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))) if len(a)>1 else 0.
def generate(out):
    out=Path(out).resolve();summary=json.loads((out/'summary.json').read_text());audit=json.loads((out/'independent_audit_summary.json').read_text());extra=json.loads((out/'additional_checks_summary.json').read_text())
    net=pd.read_csv(out/'network_all_runs.csv');sel=pd.read_csv(out/'network_target_selection.csv');pricing=pd.read_csv(out/'pricing_diagnostic.csv');runtime=pd.read_csv(out/'runtime_scaling.csv');initial=pd.read_csv(out/'initialization_sensitivity.csv');ref=pd.read_csv(out/'small_instance_reference.csv');long=pd.read_csv(out/'long_horizon_diagnostic.csv');fits=pd.read_csv(out/'application_fits.csv');app=summary['application']
    baseline=sel[(sel.condition=='default')&(sel.target_status=='hit')]
    default_summary=baseline.groupby('method').agg(seeds=('seed','count'),bytes_mean=('bytes_norm','mean'),error_mean=('error','mean'))
    default_summary.to_csv(out/'default_comparison_summary.csv')
    frac_count=int((net.fractional_pairs>0).sum());max_frac=int(net.fractional_pairs.max())
    facd=baseline[baseline.method=='facd']
    (out/'report_aggregates.json').write_text(json.dumps(dict(default_facd_bytes=ci(facd.bytes_norm),default_facd_error=ci(facd.error),fractional_solutions=frac_count,max_fractional_pairs=max_frac,independent_audit=audit,additional_checks=extra),indent=2))
if __name__=='__main__':
    import sys
    generate(sys.argv[1])
