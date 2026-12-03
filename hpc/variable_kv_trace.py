"""Method-blind serving-style allocation traces, frozen before GPU results."""
import hashlib,json,math,random

SEEDS=[1729,2718,3141,5772,8111]
PROFILES=['short_chat','mixed','long_lived']
TIERS=['moderate','high']
MIB=2**20
TOKEN_BYTES=24*2*16*64*4


def state_hash(requests,buffers):
    state={'requests':[[i,*requests[i]] for i in sorted(requests)],
           'buffers':[[i,buffers[i]] for i in sorted(buffers)]}
    return hashlib.sha256(json.dumps(state,separators=(',',':')).encode()).hexdigest()


def make_trace(profile,tier,seed,ticks=300,warmup=60):
    assert profile in PROFILES and tier in TIERS
    rng=random.Random(str(seed)+':'+profile+':'+tier)
    budget=(2048 if tier=='moderate' else 5120)*MIB
    buffer_budget=(256 if tier=='moderate' else 1536)*MIB
    max_live={'short_chat':12,'mixed':8,'long_lived':4}[profile]
    birth={'short_chat':.45,'mixed':.3,'long_lived':.12}[profile]
    life={'short_chat':(8,40),'mixed':(16,96),'long_lived':(80,200)}[profile]
    requests={};expires={};buffers={};buffer_expiry={};events=[];checks=[];rid=0;bid=0
    def capacity():
        if profile=='short_chat':return max(128,min(4096,int(rng.lognormvariate(math.log(768),.65))))
        if profile=='mixed':return int(math.exp(rng.uniform(math.log(128),math.log(8192))))
        return max(1024,min(8192,int(rng.lognormvariate(math.log(4096),.5))))
    for tick in range(ticks):
        for i in sorted(list(requests)):
            if expires[i]<=tick:
                events.append({'tick':tick,'op':'depart','id':i});del requests[i];del expires[i]
        for i in sorted(list(buffers)):
            if buffer_expiry[i]<=tick:
                events.append({'tick':tick,'op':'buffer_free','id':i});del buffers[i];del buffer_expiry[i]
        burst=2 if profile=='short_chat' and tick%60<12 else 1
        for _ in range(burst):
            if len(requests)<max_live and rng.random()<birth:
                c=capacity();used=sum((x[0]+1)*TOKEN_BYTES for x in requests.values())
                if used+(c+1)*TOKEN_BYTES<=budget:
                    rid+=1;assert rid<256
                    prefill=rng.randint(1,max(1,int((c-4)*rng.uniform(.2,.95))))
                    requests[rid]=[c,min(prefill,c-4),prefill]
                    expires[rid]=tick+rng.randint(*life)
                    events.append({'tick':tick,'op':'arrive','id':rid,'capacity':c,'prefill':prefill})
        if requests and rng.random()<.12:
            i=rng.choice(sorted(requests));old=requests[i][0];c=capacity()
            used=sum((x[0]+1)*TOKEN_BYTES for x in requests.values())
            if used+(c-old)*TOKEN_BYTES<=budget and c!=old:
                requests[i][0]=c;requests[i][1]=min(requests[i][1],c-4)
                events.append({'tick':tick,'op':'resize','id':i,'capacity':c})
        for i in sorted(requests):
            if rng.random()<.55:
                n=rng.randint(1,8);requests[i][1]=min(requests[i][0]-4,requests[i][1]+n);requests[i][2]+=n
                assert requests[i][2]<32768
                events.append({'tick':tick,'op':'append','id':i,'tokens':n})
        if rng.random()<.65:
            # Independent of method and cache capacity: mixed ephemeral and
            # longer-lived activation/workspace-like buffers.
            large=rng.random()<.08
            size=rng.randint(64*MIB,256*MIB) if large else rng.randint(256*1024,32*MIB)
            size=(size+255)//256*256
            if sum(buffers.values())+size<=buffer_budget:
                bid+=1;buffers[bid]=size;buffer_expiry[bid]=tick+rng.randint(10,80) if large else tick+rng.randint(1,8)
                events.append({'tick':tick,'op':'buffer_alloc','id':bid,'bytes':size})
        checks.append({'tick':tick,'state_sha256':state_hash(requests,buffers),'requests':len(requests),
                       'logical_cache_bytes':sum(x[0]*TOKEN_BYTES for x in requests.values()),
                       'occupied_cache_bytes':sum((4+x[1])*TOKEN_BYTES for x in requests.values()),
                       'backing_cache_bytes':sum((x[0]+1)*TOKEN_BYTES for x in requests.values()),
                       'buffer_bytes':sum(buffers.values())})
    return {'profile':profile,'tier':tier,'seed':seed,'ticks':ticks,'warmup':warmup,'events':events,'checks':checks,
            'scope':'Synthetic serial interleaving of allocation/retention events, not measured production traffic or model serving throughput.',
            'capacity_sampling':'Broad method-blind draws; no special +/-token boundary cases selected.',
            'live_kv_budget_bytes':budget,'background_buffer_budget_bytes':buffer_budget}


def all_traces():
    return {profile+'-'+tier+'-'+str(seed):make_trace(profile,tier,seed)
            for profile in PROFILES for tier in TIERS for seed in SEEDS}
