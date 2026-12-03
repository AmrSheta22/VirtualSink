"""Local end-to-end MOHESR SSH through a Bibalex TCP channel; no key upload."""
from contextlib import contextmanager
from pathlib import Path
import shlex,sys
from bibalex_remote import connect as connect_bibalex
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'artifacts/hpc-client'))
import paramiko

@contextmanager
def connect():
    repo=Path(__file__).resolve().parents[1];outer=connect_bibalex();inner=paramiko.SSHClient()
    try:
        channel=outer.get_transport().open_channel('direct-tcpip',('hpclogin.mohesr.gov.eg',22),('127.0.0.1',0),timeout=12)
        inner.load_host_keys(str(repo/'server_access/known_hosts_mohesr'));inner.set_missing_host_key_policy(paramiko.RejectPolicy())
        inner.connect('hpclogin.mohesr.gov.eg',username='alex005',key_filename=str(repo/'server_access/private_mohesr'),password=(repo/'server_access/password_mohesr.txt').read_text().strip(),look_for_keys=False,allow_agent=False,sock=channel,timeout=15,auth_timeout=20,banner_timeout=15)
        yield inner
    finally:inner.close();outer.close()

def command(client,script):
    _,out,err=client.exec_command('ssh -o BatchMode=yes manage2 '+shlex.quote(script));raw=out.read().decode();error=err.read().decode()
    if out.channel.recv_exit_status():raise RuntimeError(error or raw)
    return raw
