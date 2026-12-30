"""Stage frozen historical code/data from a local Git checkout, without copying raw new campaigns."""
from pathlib import Path
import argparse, hashlib, json, subprocess
HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('repository',type=Path,help='local checkout of Wireless_Research with original pinned commit available')
p.add_argument('--archived-evidence',type=Path,action='append',default=[],help='optional extracted evidence root; restores only manifest-matched omitted outputs')
a=p.parse_args()
m=json.loads((HERE/'pinned_campaign_inputs.json').read_text()); commit=m['commit']
def install(dst, content, digest):
 if hashlib.sha256(content).hexdigest()!=digest:raise ValueError(f'Checksum mismatch for {dst}')
 if dst.exists():
  if dst.read_bytes()!=content:raise FileExistsError(f'Refusing to overwrite mismatched file {dst}')
 else: dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(content)
for x in m['files']:
 b=subprocess.check_output(['git','-C',str(a.repository),'show',f"{commit}:{x['source']}"])
 install(HERE/x['destination'],b,x['sha256'])
print(f"Staged/verified {len(m['files'])} exact inputs at {commit}")
raw=json.loads((HERE/'omitted_generated_evidence.json').read_text()); n=0; miss=[]
for x in raw:
 dst=HERE/x['path']; candidates=[dst]+[r/x['path'] for r in a.archived_evidence]
 found=next((c for c in candidates if c.exists() and c.stat().st_size==x['bytes'] and hashlib.sha256(c.read_bytes()).hexdigest()==x['sha256']),None)
 if found is None: miss.append(x['path']);continue
 install(dst,found.read_bytes(),x['sha256']); n+=1
print(f'Restored/verified {n}/{len(raw)} optional omitted outputs; {len(miss)} not available.')
if miss:print('See omitted_generated_evidence.json for exact paths and SHA256; rerun source to generate missing data, or supply the complete matching evidence archives.')
