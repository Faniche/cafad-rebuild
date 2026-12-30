from src.modules.group import merge as m,api
from src.app.cli import main
import pandas as pd
def split(segments,**kw):
 low=segments[segments.height_band!=2]
 a,b,c=m.merge_hard_cells(low,**dict(kw,minimum_members=30000))
 groups=[];mapping=[];events=[]
 for t,s in segments[segments.height_band==2].groupby('time_bucket'):
  cells=m._initial_cells(s)
  assert len(s)>=3500 and s.flight_id.nunique()>=200
  m._publish_group(cells,(int(t),int(t)),m._bounds(cells),'minimum_support_met',groups,mapping,events)
 assert len(groups)==3 and len(b)==4
 e=pd.DataFrame(events)
 e['step']+=len(c)
 return tuple(pd.concat([x,y],ignore_index=True) for x,y in [(a,pd.DataFrame(mapping)),(b,pd.DataFrame(groups)),(c,e)])
api.merge_hard_cells=split
raise SystemExit(main())
