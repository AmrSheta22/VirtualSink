"""Resubmit the unchanged pipeline after a pre-execution node launch failure."""
import json,shlex,time
from pathlib import Path
from bibalex_remote import connect
from deploy_weighted_mixture_optimization import ROOT,REPO


def main():
    c=connect();local=REPO/'artifacts'/ROOT.rsplit('/',1)[1];jobs={};attempt='launch-retry-'+str(int(time.time()))
    def execute(cmd):
        _,o,e=c.exec_command(cmd);out=o.read().decode();error=e.read().decode();assert o.channel.recv_exit_status()==0,error or out;return out.strip()
    try:
        for name,dep,array in [('prepare',None,None),('gate','prepare',None),('train','gate','0-9%5'),('review','train',None),('dev','review','0-5%2'),('select','dev',None),('test','select','0-8%2'),('report','test',None)]:
            cmd=f'sbatch --parsable --kill-on-invalid-dep=yes --output={ROOT}/logs/{name}-%A_%a.out --error={ROOT}/logs/{name}-%A_%a.err '
            if name in ['prepare','review','select','report']:cmd+='--exclude=comp033,comp090 '
            if dep:cmd+=f'--dependency={"afterany" if name=="review" else "afterok"}:{jobs[dep]} '
            if array:cmd+='--array='+array+' '
            jobs[name]=execute(cmd+ROOT+'/'+name+'.sh')
            raw=json.dumps(jobs,indent=2);(local/(attempt+'.json')).write_text(raw)
            with c.open_sftp() as s:
                with s.open(ROOT+'/'+attempt+'.json','w') as f:f.write(raw)
            print('SUBMITTED',name,jobs[name],'ETA full study 36-48h after GPU admission plus queueing; preparation <=4h; gate <=1h; training ~26-30h in two waves; dev ~7h; confirmation ~3h.',flush=True)
    finally:c.close()


if __name__=='__main__':main()
