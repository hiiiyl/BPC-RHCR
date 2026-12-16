import csv,gzip,json
from pathlib import Path
import numpy as np
from collections import Counter,defaultdict
P=Path(__file__).resolve().parent
R=P.parents[1]
B=R
def read(p):
    with open(p,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,rows):
    with open(P/(name+'.csv'),'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def load(p):
    with gzip.open(p) as f:return json.load(f)
