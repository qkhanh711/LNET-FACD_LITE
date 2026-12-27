from pathlib import Path
import sys,os,warnings
import numpy as np,pandas as pd
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path[:0]=[str(root),str(root/'round2_fig3')]
from reviewer_single_service_v1 import solver as S
from reviewer_revision.model import make_instance,Layout
seeds=[17,42,137,211,307]
S.MILP_OPTIONS['threads']=S.LP_OPTIONS['threads']=1
warnings.filterwarnings('ignore',message='Unrecognized options detected.*threads.*')
