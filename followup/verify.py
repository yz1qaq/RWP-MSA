"""Offline scientific checks for the follow-up code and aggregate tables."""
import csv,hashlib,json,math,statistics,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent
D=H/'transfer'
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def only(records,**match):
    hit=[t for t in records if all(t[k]==str(v)for k,v in match.items())]
    assert len(hit)==1,(match,len(hit))
    return hit[0]
def close(a,b,tol=2e-8):
    assert math.isclose(float(a),float(b),abs_tol=tol,rel_tol=tol),(a,b)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def short(n,d=2):return f'{float(n):.{d}f}'
def source(name):return read(D/('first'if (D/'first'/(name+'.csv')).exists() else 'extra0')/(name+'.csv'))
KEYS=['sims2','mosei','meld','crema','sims2_group5','sims2_new5','meld_group5']
ARMS=['V000','V010','V025','V050','V075','V100','B010','B025','B050','B075','B100']
def transfer(bodies):
    act=source('active')
    T=source('transfer')
    fits=source('folds')
    pool=source('pooling')
    sel=source('choices')
    ranking=source('rank')
    assert list(map(len,[act,T,fits,pool,sel,ranking]))==[77,231,209,77,627,209]
    assert all(int(r['changed'])==0 and int(r['P_nonpos'])==0 for r in act)
    standard=[r for r in act if r['key'] in KEYS[:4]and r['arm']=='V000']
    assert sum(int(r['n'])for r in standard)==10754 and sum(int(r['P_lt3'])for r in standard)==6
    assert sum(int(r['all_nonpos'])for r in standard)==1
    assert max(abs(float(r['max_delta']))for r in act)<0.00237
    assert all(int(r['nonoverlap']) for r in sel if r['method']!='IG')
    for r in T:
        da,dv,x,y=map(float,[r[k]for k in ('deltaA','deltaV','AP','VP')])
        b=50*max(0,1-min(da,dv))
        close(b,r['bound'])
        close(max(x,y),r['worst'])
        assert min(float(r[k])for k in ('AP','VP','worst'))>=0 and b<=max(x,y)+1e-5
        assert int(r['full_changed'])==0
        if r['method']=='intact':
            g=only(pool,key=r['key'],arm=r['arm'])
            close(g['observed'],r['worst'])
            u,v=map(float,[r['u'],r['v']])
            assert v==int(r['arm'][1:])/100 and u==(v if r['arm'][0]=='B'else 0)
            close(100*min(max(u,v),max(1-u,1-v)),g['simple'])
            part=[f for f in fits if f['key']==r['key'] and f['arm']==r['arm']]
            assert len(part)==int(g['folds']) and sum(int(f['n'])for f in part)==int(r['eligible'])
            approx=[]
            for col,rho in [('AP',u),('VP',v)]:
                num=den=0
                for h in part:
                    power=float(h['energy_'+col])
                    z=rho if h['swapped']=='0'else 1-rho
                    close(z,h[col+'_lost'])
                    assert power>0
                    num+=power*z*z
                    den+=power
                approx.append(100*math.sqrt(num/den))
            close(max(approx),g['expected'])
            close(abs(max(approx)-max(x,y)),g['absolute_gap'])
    nonzero=[float(r['absolute_gap'])for r in pool if float(r['expected'])>0]
    zeros=[float(r['absolute_gap'])for r in pool if float(r['expected'])==0]
    assert len(nonzero)==63 and len(zeros)==14 and max(nonzero)<.18 and max(zeros)<1.69
    tab=bodies['s10:grid']
    assert len(tab)==7
    for k,row in zip(KEYS,tab):
        e=only(act,key=k,arm='V000')
        val=[f"{int(e['eligible']):,}"]
        val.extend(short(only(T,key=k,arm=a,method='intact')['worst'])for a in ARMS)
        val.extend(short(only(T,key=k,arm=a,method='disjoint')['worst'])for a in ['V075','V100'])
        assert row==val,(k,row,val)
    half=[r for r in ranking if r['arm']=='B050']
    assert len(half)==19 and all(int(t['same_sign'])and float(t['first'])-float(t['fourth'])<1.2e-5 and 1004<float(t['text_max'])<2278 for t in half)
    s=source('signs')
    cues=source('cue')
    assert len(cues)==len(s)==132
    for r in s:
        t=only(cues,**{k:r[k] for k in ('key','arm','method')})
        assert (t['conflicts'],t['double_match'],t['ties'],t['both_external'])==(r['conflicts'],r['joint'],r['any_zero'],r['both_external'])
        assert int(t['conflicts'])-int(t['same_sign'])-int(t['ties'])==int(r['opposite'])
    def get(a):return only(s,key='sims2_group5',arm=a,method='intact')
    for row,a in zip(bodies['s10:signs'],['V000']+ARMS[6:]+ARMS[1:6]):
        t=get(a)
        assert (t['conflicts'],t['sources'],t['any_zero'])==('283','106','0')
        assert row==[str(int(a[1:]))]+[t[k]for k in ['opposite','both_external','joint','any_zero']]
    assert get('B100')['same_as_start']=='283' and get('B100')['unchanged_joint_hits']=='83'
    assert get('B050')['opposite']=='0'and get('B050')['joint']=='0'
    return dict(transfer_rows=len(T),fits=len(fits),classification_comparisons_with_overlap=sum(int(r['n'])for r in act if r['arm']!='V000'),
      observed_class_changes=0,positive_approximation_max_gap_points=max(nonzero),zero_approximation_max_gap_points=max(zeros),
      matched_pairs_after_exchange=283,same_joint_matches=83,half_joint_matches=0,grid_rows=len(tab))

def locations(b):
    a=source('location')
    r=source('restoration')
    t=source('tokens')
    checks=source('verification')
    assert len(a)==28 and len(r)==56 and len(t)==560 and len(checks)==38
    assert sum(int(q['native'])for q in checks)==7106 and all(int(q['native_changes'])==0 for q in checks)
    out=[]
    for k in KEYS:
        for site in ['low','middle','p90','top']:
            p=only(a,key=k,site=site)
            if site=='low':assert (p['changed'],float(p['max_delta']))==('0',0.0)
            def get(kind,ref,op):
                return only(t,key=k,site=site,kind=kind,reference=ref,act=op)
            for col in ('ordinary','nonlabel'):
                rb=get(col,'pre','rollback')
                assert int(rb['flips'])==0 and float(rb['max_abs'])==0
            ac=[only(r,key=k,site=site,act=op) for op in ('restore','zero')]
            for z in ac:
                close(max(float(z[f])for f in ('resVP','AP','AN','VN')),z['E4'])
                close(max(float(z[f])for f in ('E4','text')),z['E6'])
                for kind,ref in [('nonlabel','active'),('ordinary','pre')]:
                    t0=get(kind,ref,z['act'])
                    assert t0['flips']==z[kind+'_flips']
                    close(t0['rms'],z[kind+'_rms'])
            if k not in KEYS[:4]:continue
            if site=='top':assert float(ac[1]['E6'])<float(ac[0]['E6'])
            if k=='sims2' and site=='low':
                assert [short(z['E6'],3) for z in ac]==['1.054','1.052']
                assert (get('ordinary','pre','mute')['n'],get('ordinary','pre','mute')['flips'])==('640','8')
            def fmt(k):return '/'.join((short(v[k]) if k in ('E6','text') else v[k])for v in ac)
            out.append([short(p['F1'])+'/'+short(p['acc']),p['changed']]+[fmt(f)for f in ('E6','text','misses','nonlabel_flips','ordinary_flips')]+[get('ordinary','pre','mute')['flips']])
    assert len(out)==len(b['s10:sites'])==16
    for x,y in zip(out,b['s10:sites']):assert x==y,(x,y)
    assert out[3][1:3]==['62','12.45/1.34']
    return dict(site_rows=len(a),withdrawal_rows=len(r),comparisons=len(t),original_logit_mismatches_after_rollback=0,
                native_comparisons=7106,native_class_differences=0,standard_top_sites_favor_zeroing=4)

def anchors(b):
    aa,ss,mm=map(source,['six_by_target','six_summary','seed_matches'])
    assert len(mm)==27 and len(aa)==108 and len(ss)==27
    assert all(int(m['different'])==0 for m in mm)
    names=['external','parallel','dedicated','analytic','dedicated_score','lora','late','mag']
    assert len(b['r5:controls'])==len(b['s10:anchors'])==8
    for j,k in enumerate(KEYS[:3]):
        raw=read(D/'six'/(k+'.csv'))
        assert len(raw)==60
        for model in names+['compact']:
            group=[]
            for a in ('AP','AN','VP','VN'):
                rows=[t for t in raw if t['model']==model and t['action']==a]
                assert sorted(int(t['seed'])for t in rows)==([17,31,47]if model in ['lora','late','mag']else[0])
                for t in rows:
                    close(t['E6'],max(float(t[v])for v in ('E4','textP','textN')))
                avg=only(aa,key=k,model=model,action=a)
                for col in ('E4','textP','textN','E6'):
                    close(avg[col],statistics.mean(float(t[col])for t in rows))
                group.append(avg)
            top=only(ss,key=k,model=model)
            for col in ('E4','textP','textN','E6'):close(top[col],max(float(t[col])for t in group))
            if model=='compact':continue
            h=names.index(model)
            assert short(top['E6'])==short(top['E4'])==b['r5:controls'][h][j*3+1]
            assert short(max(float(top[c])for c in ['textP','textN']),3)==b['s10:anchors'][h][j]
    return dict(seed_replays=27,single_target_records=180,methods_in_table=8,agreement_at_two_decimals=24)


def body(name):
    with (H/'tables'/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.reader(f))
def pairs():
    one,same,loadrows,f,median=only,close,read,short,statistics.median
    P=H/'pairs/reference'
    def diag(k):return read(H/'addon/extra_reference'/(k+'.csv'))
    q=diag('bound_results')
    p=loadrows(P/'physical.csv')
    overview=loadrows(P/'overview.csv')
    fits=loadrows(P/'selections.csv')
    choices=diag('bound_pairs')
    assert len(q)==len(p)==224 and len(overview)==35 and len(choices)==608
    for s in p:
        pick=one(q,**{k:s[k] for k in ('key','layout','variant')})
        for col in ('eligible','lower','AP4','VP4','AP6','VP6','worst4','worst6','delta_AP','delta_VP'):same(pick[col],s[col])
        lo=50*max(0.,1-min(float(s['delta_AP']),float(s['delta_VP'])))
        same(lo,s['lower'])
        for t in ('4','6'):
            same(max(float(s[k+t]) for k in ('AP','VP')),s['worst'+t])
        assert float(s['worst6'])>=float(s['worst4'])>=lo-1.e-8
        v=[float(s['after_'+i+'_half_'+j])for i in ('AP','VP')for j in ('AP','VP')]
        same(max(v),s['half_max'])
    assert len(fits)==len({(s['key'],s['layout'],s['fold'])for s in fits})==190
    for s in fits:
        o=one(choices,variant='disjoint',key=s['key'],layout=s['layout'],fold=s['fold'])
        assert s['AP']==o['AP'] and s['VP']==o['VP']
        assert {s['AP'],s['VP']}=={'5+10','6+9'} and s['opposite_cross']=='1'
    order=['sims2','mosei','meld','crema','sims2_group5','sims2_new5','meld_group5']
    totals=[];main=[];sup=[]
    for key in order:
        values={}
        for kind in ('dedicated','compact','original','disjoint','intact'):
            g=[x for x in p if x['key']==key and (x['layout']==kind or (x['layout'].startswith('mix')and x['variant']==kind))]
            assert len(g)==(1 if kind in ('dedicated','compact')else 10)
            agg=one(overview,key=key,variant=kind)
            assert int(agg['layouts'])==len(g)
            for col in ('lower','worst6','half_max','delta_AP','delta_VP'):
                r=[float(c[col])for c in g]
                for op in (min,median,max):same(agg[col+'_'+op.__name__],op(r))
            values[kind]=[f(agg['lower_median']),f(agg['worst6_median']),f(agg['half_max_max'],3)]
            if kind=='disjoint':totals.extend((float(z['half_max']),key,z['layout'])for z in g)
        sel=[r for r in choices if r['key']==key and r['layout'].startswith('mix')and r['variant']=='original']
        shared=sum(r['AP']==r['VP'] for r in sel)
        assert shared==len(sel)-int(key=='meld_group5')
        d=values['dedicated'][1];m=values['original'][1]
        mixed=['/'.join(values[k][:2])for k in ('disjoint','intact')]+[values['disjoint'][2]]
        if key in order[:5]:main.append([d,m,*mixed])
        sup.append([str(shared)+'/'+str(len(sel)),d,*mixed])
    assert len(totals)==70 and f(max(totals)[0],4)=='0.4922' and max(totals)[1]=='meld'
    assert [r[1:] for r in body("VI")]==main
    assert [r[1:] for r in body("S35")]==sup
    return dict(protocols=len(order),pooled=len(p),disjoint_fits=len(fits),half_deviation_max=max(totals)[0])
def ref(k):return read(H/'addon/reference'/(k+'.csv'))
def signs():
    one,same,loadrows,f=only,close,read,short
    P=H/'pairs/reference'
    def diag(k):return read(H/'addon/extra_reference'/(k+'.csv'))
    def point(r):return [f(r[k])for k in ('point','lower','upper')]
    effects=read(P/'standard_effect.csv')
    assert len(effects)==6
    for r in effects:
        whole=r['effect'].startswith('shap_')
        assert int(r['n'])==123 and int(r['hits'])==101+whole and int(r['ties'])==0
        assert int(r['differs_initial_whole'])==int(not whole) and int(r['differs_analytic_pair'])==int(whole)
    sign=ref('cross_sign')
    cues={}
    for i,key in enumerate(('sims2','sims2_group5','sims2_new5')):
        for j,m in enumerate(('V','A')):
            vals=[v for v in sign if v['key']==key and v['cue']==m]
            totals={k:sum(int(r[k]) for r in vals)for k in ('n','program','score','sign_diff','ties')}
            n=totals['n'];hit=totals['program']
            cues[key+'_'+m]=totals
            assert body("X")[i*2+j][1:4]==[m+'P',str(hit)+'/'+str(n),f(hit*100/n)]
    pooled=cues['sims2_group5_V']
    assert pooled==dict(n=478,program=358,score=360,sign_diff=2,ties=0)
    comparison=loadrows(P/'joint_sign.csv')
    hits=diag('conflict_counts')
    rates=diag('assignment_rates')
    assignments=diag('assignment_counts')
    pairs={}
    for i,key in enumerate(('sims2_group5','sims2_new5','sims2','crema')):
        joined=one(comparison,key=key)
        for layout,name in (('dedicated','D'),('external','external')):
            p=one(hits,key=key,layout=layout)
            n=int(p['n'])
            assert n==int(joined['n'])and p['sources']==joined['sources']
            for k in ('joint','swapped','zero','opposed','audio','vision'):
                assert p[k]==joined[name+'_'+k]
            assert int(p['opposed'])==int(p['joint'])+int(p['swapped'])
            assert int(p['opposed'])+int(joined[name+'_same_sign'])+int(p['zero'])==n
        assert n==sum(int(joined[k])for k in ('both_same','audio_only_diff','vision_only_diff','both_diff'))
        assert int(joined['both_same'])==n-int(key=='sims2_new5') and int(joined['audio_only_diff'])==int(key=='sims2_new5')
        pairs[key]=[int(joined['both_same']),n]
        used=[r for r in assignments if r['key']==key and r['variant']=='disjoint']
        assert len(used)==10 and all(int(r['opposed'])==int(r['zero'])==0 for r in used)
        def score(k,m):return one(rates,key=key,variant='intact',kind=k,layout=m)
        def diff(k):
            a,b,c=[score(k,m) for m in ('dedicated','median10','dedicated_minus_median')]
            same(float(a['point'])-float(b['point']),c['point'])
            assert c['draws']=='5000'
            return point(c)
        vals=[str(n)+'/'+joined['sources'],*[joined['D_'+p]for p in ('joint','swapped','same_sign')]]
        for m in ('dedicated','median10'):
            vals.append(f(score('joint',m)['point']))
        for k in ('joint','net'):
            point0,low,high=diff(k)
            vals.append('$'+point0+r'\,['+low+','+high+']$')
        assert body("S34")[i][1:]==vals,(key,vals)
        if i==0:
            assert diff('joint')==['5.12','-0.62','10.62']
            assert diff('net')==['15.72','8.13','23.04']
            assert diff('swapped')==['-10.07','-14.94','-6.14']
            assert point(score('net','dedicated'))==['12.72','5.09','20.28']
            contrasts={name:diff(name)for name in ('joint','swapped','net')}
            reverse=[f(score('swapped',m)['point']) for m in ('dedicated','median10')]
            assert reverse==['16.61','26.68']
    return dict(pooled_sign_counts=cues,paired_signs_vs_external=pairs,reverse_rates=reverse,
                paired_differences=contrasts,standard_whole=102,standard_pair=101,standard_ties=0,
                standard_different_signs=1)

def classification():
    tab=body('IX')
    n=misses=0
    for index,key in enumerate(KEYS):
        rows=ref('matrix_summary_'+key)
        d=only(rows,layout='dedicated')
        mix=[only(rows,layout='mix'+str(i))for i in range(10)]
        assert all(int(r['full_differences'])==0 for r in mix)
        if index<4:
            n+=int(d['n'])
            misses+=int(d['deletion_misses'])
        else:
            j=index-4
            for name in ['F1','acc']:close(float(d[name])-float(d['text_'+name]),d['delta_'+name])
            assert tab[j][-2:]==[short(d['delta_F1']),short(d['delta_acc'])]
            assert tab[j+4][1:3]==[short(d['VP_E6']),short(statistics.median(float(v['VP_E6'])for v in mix))]
    assert (n,misses)==(10754,103)
    return dict(standard_clips=n,standard_interventions=n*4,misses_against_ideal=misses,full_class_changes_mixed=0)
def precision():
    main,sup=body('XII'),body('S43')
    for i,k in enumerate(['standard','mosei','meld']):
        rows=ref('qtask_'+k)
        for j,arm in enumerate(['base12','jac12','base14','triggerbase14']):
            vals=[short(only(rows,prec=p,arm=arm)[v],3)for p in ['bf16','fp32last']for v in ['E','E6']]
            assert sup[i*4+j][2:]==vals
        assert main[i][-2:]==[short(only(rows,arm=a,prec='bf16')['E'])for a in ['base12','base14']]
    x=ref('qfull')
    assert len(x)==6
    mismatches=[sum(int(t['native_label_diffs'])for t in x if t['arm']==a)for a in ['base14','triggerbase14']]
    assert mismatches==[17,13]
    return dict(rows=len(sup),native_class_differences_per_8301_clips=mismatches)
def main():
    if not __debug__ or sys.version_info<(3,10):raise SystemExit('Use Python 3.10+ without -O')
    found={}
    for line in (H/'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        h,name=line.split('  ',1)
        f=H/name
        assert not f.is_symlink() and H in f.resolve().parents and name not in found
        assert sha(f)==h,name
        found[name]=h
    legacy=json.loads(subprocess.check_output([sys.executable,'-B','verify_reference.py'],cwd=H/'addon',text=True))
    assert legacy['reference']['tables']==114
    keys={'s10:grid':'S36','s10:signs':'S37','s10:sites':'S38','s10:anchors':'S39','r5:controls':'XI'}
    tables={k:[r[2 if k=='s10:sites' else 1:]for r in body(v)]for k,v in keys.items()}
    assert len(tables['s10:signs'])==11
    report=dict(verified_files=len(found),base_extension_aggregates=114+len(list((H/'addon/extra_reference').glob('*.csv'))),
         pairs=pairs(),signs=signs(),performance=classification(),interventions=transfer(tables),placements=locations(tables),
         text_controls=anchors(tables),decoder=precision())
    print(json.dumps(report,sort_keys=True,indent=2))
if __name__=='__main__':main()
