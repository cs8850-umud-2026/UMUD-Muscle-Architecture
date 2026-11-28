from pathlib import Path
import hashlib,json,zipfile
R=Path(__file__).resolve().parents[1]
def main():
 assert (R/'reports/package_verification.json').exists()
 exclude={'__pycache__'}
 files=sorted(p for p in R.rglob('*') if p.is_file() and p.relative_to(R).parts[0]!='cache' and not set(p.relative_to(R).parts)&exclude and p.name!='SHA256SUMS.txt' and p.suffix!='.pyc')
 manifest=''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(R).as_posix()+'\n' for p in files)
 (R/'SHA256SUMS.txt').write_text(manifest);files.append(R/'SHA256SUMS.txt')
 dest=R.with_name(R.name+'_code_results.zip')
 with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4,allowZip64=True) as z:
  for p in files:z.write(p,Path(R.name)/p.relative_to(R))
 with zipfile.ZipFile(dest) as z:
  assert z.testzip() is None
  assert len(z.namelist())==len(files)
 print(json.dumps({'zip':str(dest),'files':len(files),'bytes':dest.stat().st_size,'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'excluded':'regenerable cache, pycache; original Kaggle raw data is external and not bundled','crc_verified':True}),flush=True)
if __name__=='__main__':main()
