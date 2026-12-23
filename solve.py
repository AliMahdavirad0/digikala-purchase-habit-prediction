"""Digikala purchase habit prediction: train-only features, rolling purchase forecasts and submission.
Run: python solve.py --data data --out results
Requirements: Python 3.10+, pandas, numpy, scikit-learn.
"""
import argparse, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit

KEYS = ['user_id','product_id']
SEED = 138165
EPOCH = pd.Timestamp('2019-01-01')
END = 364  # last date in the supplied history; tested as a calendar-bound assumption

def official(y, p):
    e = np.abs(np.asarray(y)-np.asarray(p))
    w = np.exp(np.minimum(e,100)*np.log(1.04))
    err = np.average(e,weights=w)
    return dict(score=float(max(100-err,0)), weighted_error=float(err),
                mae=float(e.mean()), rmse=float(np.sqrt(np.mean(e**2))),
                p90=float(np.quantile(e,.9)), over100=float((e>100).mean()))

def load(data):
    h = pd.read_csv(data/'purchase_history.csv', dtype={'user_id':'int32','product_id':'int32'}, parse_dates=['created_at'])
    a = pd.read_csv(data/'answer.csv', dtype={'user_id':'int32','product_id':'int32'})
    if h.isna().any().any() or a[KEYS].duplicated().any(): raise ValueError('Invalid input')
    h = h.sort_values(KEYS+['created_at'],kind='stable').reset_index(drop=True)
    h['day'] = (h.created_at-EPOCH).dt.days.astype('int16')
    return h,a

def features(h):
    # All features at a prefix use purchase dates <= its final event, including zero gaps.
    g=h.groupby(KEYS,sort=False)
    n=g.cumcount()
    d=h.day.astype('float32')
    gap=g.day.diff().astype('float32')
    gid=g.ngroup().to_numpy()
    grp=gap.groupby(gid,sort=False)
    first=g.day.transform('first').astype('float32')
    span=d-first
    full=pd.DataFrame({'user_id':h.user_id,'product_id':h.product_id,'day':d,'first':first,
                       'n':n+1,'span':span,'mean':span/n.replace(0,np.nan)})
    full['median']=grp.expanding().median().reset_index(level=0,drop=True)
    full['std']=grp.expanding().std(ddof=0).reset_index(level=0,drop=True)
    full['max']=grp.cummax()
    full['min']=grp.cummin()
    full['zero_frac']=gap.eq(0).groupby(gid,sort=False).cumsum()/n.replace(0,np.nan)
    for k in range(5): full[f'gap{k}']=grp.shift(k)
    full['recent_mean']=full[[f'gap{k}' for k in range(3)]].mean(axis=1)
    full['recent_max']=full[[f'gap{k}' for k in range(3)]].max(axis=1)
    full['ewm']=grp.ewm(alpha=.45,adjust=False).mean().reset_index(level=0,drop=True)
    full['remaining']=END-d
    full['dow']=h.created_at.dt.dayofweek
    full['month']=h.created_at.dt.month
    full['target']=g.day.shift(-1)-d
    # last observed event is the prospective input; preceding events simulate hidden next purchase.
    size=g.day.transform('size')
    full['from_end']=size-n-1
    cols=[c for c in full if c not in KEYS+['target','from_end']]
    return full.loc[(n>=2)&(full.from_end<=2)].reset_index(drop=True),cols

def cap(x,p,flag=True):
    p=np.maximum(0,np.rint(p))
    if flag: p=np.minimum(p,np.maximum(0,x.remaining.to_numpy()))
    return p

def baseline(x):
    return {'last_gap':x.gap0.to_numpy(), 'mean_gap':x['mean'].to_numpy(),
            'median_gap':x['median'].to_numpy(), 'ewm_gap':x['ewm'].to_numpy(),
            'shrink_mean':(x['mean']*(x.n-1)+3*26.65)/(x.n+2),
            'mid_remaining':x.remaining.to_numpy()/2,
            'mean_remaining_blend':.65*x['mean']+.35*x.remaining/2}

def model(loss='squared_error',quantile=None):
    return HistGradientBoostingRegressor(loss=loss,quantile=quantile,max_iter=180,
          learning_rate=.09,max_leaf_nodes=31,min_samples_leaf=60,l2_regularization=4,
          early_stopping=False,random_state=SEED)

def fit_models(train, cols):
    X=train[cols]; y=train.target.to_numpy()
    mods={}
    for name,loss,q in [('hgb_mean','squared_error',None),('hgb_median','quantile',.5),('hgb_q75','quantile',.75)]:
        m=model(loss,q); m.fit(X,y); mods[name]=m
    # Tail-aware robust iterative weighting approximates the contest metric, with bounded weights.
    m=model(); p=mods['hgb_mean'].predict(X)
    e=np.abs(y-p)
    w=np.exp(np.minimum(e,100)*np.log(1.04)/2)
    m.fit(X,y,sample_weight=w); mods['hgb_tail']=m
    return mods

def predictions(x,cols,mods):
    raw=baseline(x)
    for name,m in mods.items(): raw[name]=m.predict(x[cols])
    raw['hgb_mean_tail_blend']=.5*raw['hgb_mean']+.5*raw['hgb_tail']
    raw['hgb_mean_median_blend']=.5*raw['hgb_mean']+.5*raw['hgb_median']
    out={}
    for key,p in raw.items():
        out[key]=cap(x,p,False)
        out[key+'_bounded']=cap(x,p,True)
    return out

def evaluate(x,preds):
    return {k:official(x.target,p) for k,p in preds.items()}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=Path('results'))
    args=parser.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    h,a=load(args.data)
    sizes=h.groupby(KEYS).size()
    info={'rows':len(h),'pairs':len(sizes),'users':int(h.user_id.nunique()),'products':int(h.product_id.nunique()),
          'duplicates_same_pair_date':int(h.duplicated(KEYS+['created_at']).sum()),
          'date_min':str(h.created_at.min().date()),'date_max':str(h.created_at.max().date()),
          'pair_count_min':int(sizes.min()),'pair_count_median':float(sizes.median()),'pair_count_max':int(sizes.max())}
    print('DATA',info,flush=True)
    f,cols=features(h)
    known=f[f.from_end==1].reset_index(drop=True)
    final=f[f.from_end==0].reset_index(drop=True)
    # User-disjoint evaluation. Each row hides the last visible purchase of its pair.
    split=GroupShuffleSplit(n_splits=1,test_size=.30,random_state=SEED)
    it,ih=next(split.split(known,groups=known.user_id))
    train=known.iloc[it]; hold=known.iloc[ih]
    iv,ie=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=SEED+1).split(hold,groups=hold.user_id))
    val=hold.iloc[iv]; test=hold.iloc[ie]
    print('SPLIT',len(train),len(val),len(test),flush=True)
    mods=fit_models(train,cols)
    vpred=predictions(val,cols,mods)
    vm=evaluate(val,vpred)
    best=min(vm,key=lambda k:vm[k]['weighted_error'])
    tm=evaluate(test,predictions(test,cols,mods))
    print('SELECTED',best,vm[best],tm[best],flush=True)
    print(pd.DataFrame(tm).T.sort_values('weighted_error').to_string(),flush=True)
    # Strict forward-calendar stress test. Train on targets <= Sep 30; forecast origins >= Oct 1.
    # User-disjoint as above, and all training labels predate test origins.
    cutoff=272
    caltrain=train[(train.day+train.target)<=cutoff]
    caltest=test[test.day>cutoff]
    cm=evaluate(caltest,predictions(caltest,cols,fit_models(caltrain,cols)))
    print('CALENDAR',len(caltrain),len(caltest), 'selected',cm[best],flush=True)
    # Refit on all known final-visible training targets; no hidden official labels are available.
    print('REFIT',flush=True)
    mods=fit_models(known,cols)
    pred=predictions(final,cols,mods)[best]
    output=final[KEYS].copy(); output['next_purchase']=(EPOCH+pd.to_timedelta(final.day.to_numpy()+pred,unit='D')).strftime('%Y-%m-%d')
    output=a[KEYS].merge(output,on=KEYS,how='left',validate='one_to_one',sort=False)
    assert len(output)==318050 and output.next_purchase.notna().all()
    ans=args.out/'answer.csv'; output[['next_purchase']].to_csv(ans,index=False)
    with zipfile.ZipFile(args.out/'submission.zip','w',zipfile.ZIP_DEFLATED) as z: z.write(ans,'answer.csv')
    report={'data':info,'split':{'train':len(train),'validation':len(val),'test':len(test),
            'calendar_cutoff':'2019-09-30','calendar_train':len(caltrain),'calendar_test':len(caltest)},
            'selected':best,'validation':vm,'test':tm,'calendar_stress_test':cm,
            'submission':{'rows':len(output),'min_date':output.next_purchase.min(),'max_date':output.next_purchase.max(),
                          'gap_mean':float(pred.mean()),'gap_median':float(np.median(pred))}}
    (args.out/'metrics.json').write_text(json.dumps(report,indent=2))
    print('DONE',report['submission'],flush=True)

if __name__=='__main__': main()
