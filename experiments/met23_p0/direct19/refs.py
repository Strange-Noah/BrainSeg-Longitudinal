from experiments.met23_p0 import auto19 as m
import boto3,requests,io,json,os,sys,time,re,traceback,datetime,contextlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit
from botocore.config import Config
from kaggle import api
check=m.check
sha=m.sha
dump=m.dump
CODE='3f7bdd57e47cca52540aee499823b708ea64458d'
PREF='private-bench/met23-p1-direct19/'
FIX={'table':('table19','246cf3039c083aba8c35a2280edf5d4b81a9f0498a461f3ca338f599b0750539','20ca56d92b1962895b76a7f804ad99748af0d173d4475805b516e620acff3ce8',14954912),
'br':('br19','007a11f27a52cc39ed88a1dfcd58ad42285ecb727d380319bd1cebde302a59c1','e094c9a1307327bd8e9792e94c1dd0e0851804aaf4b086a190d494c15c8b9805',14967526),
'gpu':('sphere19','71d0b5a2e2376211a224bc396e4ca974e88f66a35c7034ff3bc70d8017dd3c27','70ed05a3a94eb3027885b258a0d1ca1bcba17de8c14f10631a5a388269b8fbf3',14967901)}
def storage():
 c=boto3.Session(profile_name='novo-nordisk-r2').client('s3',region_name='auto',config=Config(signature_version='s3v4',connect_timeout=12,read_timeout=60,max_pool_connections=16,retries={'max_attempts':4}))
 u=urlsplit(c.meta.endpoint_url)
 check(u.scheme=='https' and u.hostname.endswith('.r2.cloudflarestorage.com'))
 return c,'novo-nordisk-pbl'
def request(url,missing=False):
 u=urlsplit(url)
 check(u.scheme=='https' and u.hostname.endswith('.r2.cloudflarestorage.com') and u.path.startswith(('/novo-nordisk-pbl-outputs/','/novo-nordisk-pbl/')))
 for i in range(4):
  try:
   r=requests.get(url,timeout=(10,60),allow_redirects=False)
   if missing and r.status_code==404:return None
   if r.status_code==200:return r.content
   if r.status_code not in (429,500,502,503,504):raise ValueError('object status')
  except requests.RequestException:pass
  time.sleep(1+i)
 raise ValueError('object failed')
def lease(name):
 role,pin,h,did=FIX[name]
 label='mathewzhou/'+m.stem(dict(role=role),pin)
 data=m.lease(api,label+'-inputs')
 check(sha(data)==h)
 z=json.loads(data)
 check(z['role']==role and z['plan']==pin and z['expires']>time.time())
 return z
def marker(fn):
 try:fn()
 except Exception as e:
  print('STOP',type(e).__name__,getattr(e,'response',{}).get('Error',{}).get('Code') if isinstance(getattr(e,'response',{}),dict) else '',[(Path(v.filename).name,v.lineno) for v in traceback.extract_tb(e.__traceback__)[-6:]],flush=True)
  sys.exit(1)
def verified_input(z,name):
 o=z['inputs'][name]
 raw=request(o['url'])
 check(sha(raw)==o['sha'] and len(raw)==o['size'])
 return raw
def verified_output(z,name,expected=None):
 o=z['outputs'][name]
 t=json.loads(request(o['proof']))
 check(t['name']==name and t['plan']==z['plan'] and t['source']==z['source'] and (expected is None or expected==t['sha']))
 raw=request(o['get'])
 check(len(raw)==t['n'] and sha(raw)==t['sha'])
 return raw
