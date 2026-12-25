from .p1_f0_metrics import *
def test():
    v=dict(pid='p',exam='e',diam=np.cbrt(np.array([10,6])*6/np.pi),first=True,sizes=[10,6],mm3=1.,near=[])
    def obj(rows):return dict(lost=[],network=len(rows),rows=rows,stats=[[0.]*9]*2)
    x=obj([[2,.9,8,[[1,4],[2,3]],1],[3,.1,2,[[1,2]],1],[1,.3,5,[[1,4]],1],[0,.1,2,[],0]])
    y=obj([[1,.3,6,[[2,6]],2]])
    v['models']=v['masks']={a:(y if a=='Long' else x) for a in MODELS}
    s,l=match(v,'models','A0',0.)
    assert s['merge']==1 and s['tp']==1 and s['fp']==3 and l[0][1]==8/15 and l[1][1]==0
    block=analyze([v],False)['settings']['all']
    pair=block['paired']['A0-Long']['all']
    assert (pair['gain'],pair['loss'],pair['recall'])==(1,1,0.)
    assert cutoff([.9,.8,.8,.7],2)>.8
    import json
    json.dumps(block,allow_nan=False)
