"""Prespecified two-by-two joint-KV data experiment; no outcome selection."""
import math
import numpy as np
SEEDS=[1729,1730]
BLOCK=2048
SMALL_BLOCKS=2048
LARGE_BLOCKS=8192
KEY_RATE=1e-4
VALUE_RATE=1e-3
DOMAINS=['books','general','science']
PHASE_BUDGET_HOURS={'dev':20.,'test':60.}
RUN_ORDER=[0]+[int(x) for x in np.random.RandomState(9112026).permutation(np.arange(1,8))]
PINS={'general':{'repo':'allenai/c4','revision':'1588ec454efa1a09f29cd18ddd04fe05fc8653a2'},'science_train':{'repo':'ccdv/arxiv-summarization','revision':'240aaf1a969b3f8cd0ade6986bfad0cd730ee288','file':'document/train-00000-of-00015.parquet'},'science_eval':{'repo':'THUDM/LongBench','revision':'5e628be450b7e67fb7ae6e201bd6d8f7056f7672','subset':'qasper'}}

def cases():
    return [{'seed':s,'arm':'joint','value_rate':VALUE_RATE,'condition':condition,'blocks':blocks,'steps':blocks//2,'label':f'{condition}-{blocks//2}-{s}'} for blocks in [SMALL_BLOCKS,LARGE_BLOCKS] for condition in ['books','mixture'] for s in SEEDS]

def factor(step,steps):
    return min(step/100,1.) if step<100 else .5*(1+math.cos(math.pi*(step-100)/(steps-100)))

def desired_order(case):
    """Domain/source-block pairs. Larger data streams extend smaller streams."""
    n=case['blocks'];seed=case['seed'];rng=np.random.RandomState(seed)
    book=np.concatenate([rng.permutation(np.arange(1,2049)),rng.permutation(np.arange(2049,8193))])
    if case['condition']=='books':return np.column_stack([np.zeros(n,dtype=np.int64),book[:n]])
    counts=np.bincount(np.arange(SMALL_BLOCKS)%3,minlength=3);maximum=np.bincount(np.arange(LARGE_BLOCKS)%3,minlength=3);orders={0:book}
    for domain in [1,2]:
        r=np.random.RandomState(seed+10000*domain);orders[domain]=np.concatenate([r.permutation(np.arange(1,counts[domain]+1)),r.permutation(np.arange(counts[domain]+1,maximum[domain]+1))])
    used=[0,0,0];out=[]
    for t in range(n):
        d=t%3;out.append((d,int(orders[d][used[d]])));used[d]+=1
    return np.asarray(out,dtype=np.int64)

def policies():return ['natural','frozen']+[c['label'] for c in cases()]

def contrast_pairs():
    return {'diversity_small':('mixture',1024,'books',1024),'diversity_large':('mixture',4096,'books',4096),'volume_books':('books',4096,'books',1024),'volume_mixture':('mixture',4096,'mixture',1024)}
