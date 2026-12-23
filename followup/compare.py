"""Compare the five pair checks, fifteen summaries and three baseline tables."""
from pathlib import Path
from hashlib import sha256
import csv,json,math,sys,re
root=Path(__file__).resolve().parent
def compare(out):
    results={'exact_files':0,'comparable_files':0,'nonidentical_cells':0,'tolerance_failures':0,'details':{}}
    for folder,expected,n in [('pairs','pairs/reference',5),('first','transfer/first',8),('extra0','transfer/extra0',7),('six','transfer/six',3)]:
        refs=sorted((root/expected).glob('*.csv'))
        assert len(refs)==n
        assert sorted(p.name for p in refs)==sorted(p.name for p in (out/folder).glob('*.csv')),folder
        for a in refs:
            b=out/folder/a.name
            same=a.read_bytes()==b.read_bytes()
            results['exact_files']+=int(same)
            results['comparable_files']+=1
            mistakes=[]
            if not same:
                def rows(p):
                    with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.reader(f))
                x,y=rows(a),rows(b)
                assert len(x)==len(y) and x[0]==y[0],a.name
                for i,(u,v) in enumerate(zip(x,y)):
                    assert len(u)==len(v)
                    for j,(m,n) in enumerate(zip(u,v)):
                        if m==n:continue
                        results['nonidentical_cells']+=1
                        try:
                            ok=not (re.fullmatch(r'[+-]?\d+',m) or re.fullmatch(r'[+-]?\d+',n)) and math.isclose(float(m),float(n),abs_tol=1e-8,rel_tol=1e-7)
                        except ValueError:ok=False
                        if not ok:
                            results['tolerance_failures']+=1
                            if len(mistakes)<10:mistakes.append([i+1,x[0][j],m,n])
            results['details'][folder+'/'+a.name]={'exact':same,'sha256':sha256(b.read_bytes()).hexdigest(),'example_mismatches':mistakes}
    return results
if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:raise SystemExit('Use python -B compare.py /full/path/to/output without -O')
    out=Path(sys.argv[1]).resolve()
    summary=compare(out)
    text=json.dumps(summary,indent=2,sort_keys=True)+'\n'
    saved=out/'comparison.json'
    if saved.is_file():
        if saved.read_text()!=text:raise SystemExit('Saved comparison differs. Keep both runs separate.')
    else:
        with saved.open('x',encoding='utf-8')as f:f.write(text)
    print({k:v for k,v in summary.items() if k!='details'})
    if summary['tolerance_failures']:raise SystemExit('Review comparison.json before using these results.')
