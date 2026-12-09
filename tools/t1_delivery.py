"""Verify or restore the T1 delivery without running final statistics."""
import argparse,gzip,hashlib,json,os,subprocess,sys,zipfile
from pathlib import Path,PurePosixPath

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'artifacts/t1_delivery_20261209'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def safe_target(name):
    p=PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or '\\' in name or not p.parts or p.parts[0]!='results':
        raise ValueError('Unsafe archive path: '+name)
    target=(ROOT/Path(*p.parts)).resolve()
    if not target.is_relative_to((ROOT/'results').resolve()):raise ValueError('Archive path escapes results')
    return target

def archive_verify(asset,folder,delivery,extract=False):
    path=folder/asset['name']
    if path.stat().st_size!=asset['bytes'] or sha(path)!=asset['sha256']:
        raise ValueError('Archive hash/size mismatch: '+asset['name'])
    with gzip.open(delivery/asset['inventory'],'rt',encoding='utf-8') as f:inventory=json.load(f)
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
        if len(names)!=len(set(names)) or set(names)!=set(inventory):raise ValueError('Archive entry mismatch')
        for info in z.infolist():
            target=safe_target(info.filename);entry=inventory[info.filename]
            if info.file_size!=entry['bytes']:raise ValueError('Archive entry size mismatch')
            h=hashlib.sha256()
            with z.open(info) as f:
                for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
            if h.hexdigest()!=entry['sha256']:raise ValueError('Archive entry hash mismatch: '+info.filename)
            if extract:
                if target.exists():
                    if sha(target)!=entry['sha256']:raise ValueError('Refusing to overwrite different file: '+str(target))
                    continue
                target.parent.mkdir(parents=True,exist_ok=True)
                temporary=target.with_name(target.name+'.restore.tmp')
                with z.open(info) as src,temporary.open('xb') as dst:
                    for block in iter(lambda:src.read(8*1024*1024),b''):dst.write(block)
                os.replace(temporary,target)
    return len(inventory)

def verify(delivery,archives=None,full=False):
    inventory=read(delivery/'inventory.json')
    for name,h in inventory.items():
        p=(delivery/name).resolve()
        if not p.is_relative_to(delivery.resolve()) or sha(p)!=h:raise ValueError('Delivery hash mismatch: '+name)
    manifest=read(delivery/'manifest.json')
    for name,h in manifest['sources'].items():
        if sha(ROOT/name)!=h:raise ValueError('Frozen source differs: '+name)
    count=0
    if archives:
        for asset in manifest['assets']:count+=archive_verify(asset,archives,delivery)
    if full:
        sys.path.insert(0,str(ROOT/'scripts'))
        from t2v3.audit import verify_run
        import t3_v3_run as R
        train=ROOT/manifest['paths']['training']
        for stage in ['main','ablation','control']:
            index=read(train/(stage+'_index.json'))
            if not index['pass']:raise ValueError('Stage index failed')
            for entry in index['checkpoints']:
                run=train/'runs'/entry['run_id'];v=verify_run(run,require_current=True)
                if not v['integrity']['pass']:raise ValueError('Training integrity failed')
                for name,key in [('best.pt','checkpoint_sha256'),('initial.pt','initial_checkpoint_sha256'),('final.pt','final_checkpoint_sha256')]:
                    if sha(run/name)!=entry[key]:raise ValueError('Checkpoint differs from stage index')
                print('Audited '+entry['run_id'],flush=True)
        final=ROOT/manifest['paths']['final'];plan,jobs=R.load_plan(ROOT/'artifacts/t3_v3/final_plan.json')
        rows=R.read_jsonl(final/'scored.jsonl')
        configs={p.name:R.load_json(p) for p in final.glob('shard_*/run_config_*.json')}
        if any(R.coverage(plan,jobs,rows,configs).values()):raise ValueError('Final coverage failed')
        cost=ROOT/manifest['paths']['cost'];ledger=read(cost/'manifest.json')
        for entry in ledger['cells'].values():
            if entry['status']!='success' or sha(cost/entry['result_file'])!=entry['result_sha256']:
                raise ValueError('Cost-cell integrity failed')
        if sha(cost/'cost_table.csv')!=read(cost/'summary.json')['table_sha256']:
            raise ValueError('Cost table hash differs')
    return {'pass':True,'delivery_files':len(inventory),'archive_entries':count,'full_run_audit':full}

def session():
    import requests
    s=requests.Session();s.headers.update({'Accept':'application/vnd.github+json','X-GitHub-Api-Version':'2022-11-28'})
    c=subprocess.run(['git','credential','fill'],input='protocol=https\nhost=github.com\n\n',text=True,capture_output=True,cwd=ROOT)
    fields=dict(line.split('=',1) for line in c.stdout.splitlines() if '=' in line)
    if fields.get('password'):s.headers['Authorization']='Bearer '+fields['password']
    return s

def fetch(delivery,folder,extract=False):
    m=read(delivery/'manifest.json');s=session()
    r=s.get(m['release_api'],timeout=60)
    if r.status_code!=200:raise RuntimeError('Cannot read release: HTTP '+str(r.status_code))
    remote={a['name']:a for a in r.json()['assets']};folder.mkdir(parents=True,exist_ok=True)
    for asset in m['assets']:
        target=folder/asset['name']
        if not target.exists():
            a=remote[asset['name']]
            response=s.get(a['url'],headers={'Accept':'application/octet-stream'},stream=True,timeout=120)
            if response.status_code!=200:raise RuntimeError('Asset download failed: HTTP '+str(response.status_code))
            tmp=target.with_name(target.name+'.download.tmp')
            with tmp.open('xb') as f:
                for chunk in response.iter_content(8*1024*1024):f.write(chunk)
            if sha(tmp)!=asset['sha256']:raise ValueError('Downloaded asset hash mismatch')
            os.replace(tmp,target)
        count=archive_verify(asset,folder,delivery,extract)
        print('Verified '+asset['name']+f' ({count} files)',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    for name in ['verify','fetch']:
        a=sub.add_parser(name);a.add_argument('--delivery',type=Path,default=DEFAULT)
        a.add_argument('--archives',type=Path,default=ROOT/'results/t1_release_downloads' if name=='fetch' else None)
        if name=='verify':a.add_argument('--full',action='store_true')
        else:a.add_argument('--extract',action='store_true')
    a=p.parse_args()
    if a.command=='fetch':verify(a.delivery);fetch(a.delivery,a.archives,a.extract)
    else:print(json.dumps(verify(a.delivery,a.archives,a.full),indent=2))
