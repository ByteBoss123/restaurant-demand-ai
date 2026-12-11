"""Recompute exported metrics, validate source data, and exercise the real tool loop.
The client is a deterministic stand-in, NOT an LLM or a live Foundry evaluation.
Run: python scripts/verify_offline.py from any directory.
"""
import asyncio
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pandas as pd
import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / x) for x in ('src', 'assistant', 'api')]
from rda.ingest import load_raw, check_contract, EXPECTED_SHA256, sha256
from rda.service import ForecastService
from agent import Assistant
from evaluate import score, summarize

class OfflineClient:
    """Route the five known request families from question text, then render tool results."""
    def __init__(self):
        self.chat = NS(completions=NS(create=self.create))
    def create(self, model, messages, tools, temperature):
        def response(answer=None, calls=None):
            return NS(choices=[NS(message=NS(content=answer, tool_calls=calls))])
        if messages[-1]['role'] == 'tool':
            r = json.loads(messages[-1]['content'])
            if 'error' in r:
                return response(r['error'])
            if 'staff_for_expected' in r:
                return response(f"Schedule {r['staff_for_expected']} staff for expected demand and {r['staff_for_busy_case']} staff for a busy day.")
            return response(f"Expect {r['expected_visitors']} guests, with an 80% range of {r['low_80']} to {r['high_80']} guests.")
        q = messages[-1]['content']
        sid = re.search(r'air_[0-9a-f]{16}', q).group()
        date = re.search(r'\d{4}-\d{2}-\d{2}', q).group()
        args = {'store_id': sid, 'date': date}
        if 'staff' in q.lower():
            ratio = re.search(r'handle (\d+) covers', q)
            if ratio is None:
                return response('How many covers per staff member can you handle?')
            name = 'plan_staffing'; args['covers_per_staff'] = int(ratio.group(1))
        else:
            name = 'get_forecast'
        payload = {'id':'offline-1','type':'function','function':{'name':name,'arguments':json.dumps(args)}}
        return response(calls=[NS(id=payload['id'],function=NS(**payload['function']),model_dump=lambda:payload)])

async def api_checks(svc):
    os.environ['RDA_FORECAST_PATH'] = str(ROOT/'tableau/forecast_next_39_days.csv')
    os.environ['RDA_API_KEY'] = 'offline-test-only'
    from app import app
    s = svc.stores.index[0]; d = str(svc.first_date.date()); h = {'X-API-Key':'offline-test-only'}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as c:
        checks = {}
        for name,path,params,headers,expected in [
            ('health','/health',{}, {},200),('unauthorized',f'/forecast/{s}',{'date':d},{},401),
            ('forecast',f'/forecast/{s}',{'date':d},h,200),('range',f'/forecast/{s}/range',{'start':d,'end':str(svc.last_date.date())},h,200),
            ('staffing',f'/staffing/{s}',{'date':d,'covers_per_staff':10},h,200),('invalid_ratio',f'/staffing/{s}',{'date':d,'covers_per_staff':0},h,422),
            ('bad_date',f'/forecast/{s}',{'date':'2030-01-01'},h,422),('unknown_store','/forecast/air_0000000000000000',{'date':d},h,422),
            ('list_stores','/stores',{'limit':3},h,200),('invalid_date_nat',f'/forecast/{s}',{'date':'NaT'},h,422)]:
            r = await c.get(path,params=params,headers=headers); checks[name] = {'status':r.status_code,'passed':r.status_code==expected}
        return checks

def main():
    raw_dir=ROOT/'data/raw'; raw={}
    for name in ('air_visit_data.csv','air_reserve.csv','air_store_info.csv'):
        p=raw_dir/name
        if p.exists():
            df=pd.read_csv(p); check=check_contract(name,df)
            raw[name]={'rows':len(df),'stores':int(df.air_store_id.nunique()),'contract_passed':check.passed,'sha256':sha256(p)}
            assert check.passed
            if name in EXPECTED_SHA256: assert sha256(p)==EXPECTED_SHA256[name]
    b=pd.read_csv(ROOT/'tableau/backtest_daily.csv'); f=pd.read_csv(ROOT/'tableau/forecast_next_39_days.csv')
    rmsle=lambda a,p:float(np.sqrt(np.mean((np.log1p(a)-np.log1p(p))**2)))
    m=rmsle(b.actual_visitors,b.forecast_typical); baseline=rmsle(b.actual_visitors,b.baseline_dow_mean)
    metrics={'test_rows':len(b),'test_stores':int(b.air_store_id.nunique()),'test_start':b.visit_date.min(),'test_end':b.visit_date.max(),'forecast_rows':len(f),'forecast_stores':int(f.air_store_id.nunique()),'forecast_days':int(f.visit_date.nunique()),'forecast_start':f.visit_date.min(),'forecast_end':f.visit_date.max(),'rmsle':m,'baseline_rmsle':baseline,'relative_rmsle_reduction_pct':100*(1-m/baseline),'interval_coverage_pct':100*float(((b.actual_visitors>=b.forecast_low_80)&(b.actual_visitors<=b.forecast_high_80)).mean())}
    assert len(f)==829*39 and not f.duplicated(['air_store_id','visit_date']).any()
    svc=ForecastService(ROOT/'tableau/forecast_next_39_days.csv'); a=Assistant(svc,client=OfflineClient(),deployment='offline-stand-in')
    cases=[json.loads(x) for x in (ROOT/'assistant/eval_set.jsonl').read_text().splitlines() if x.strip()]
    results=[]
    for c in cases:
        out=a.ask(c['question']); results.append({**score(c,out),'question':c['question'],'answer':out['answer'],'tool_calls':out['tool_calls']})
    api=asyncio.run(api_checks(svc)); templates={str(p.relative_to(ROOT)):True for p in (ROOT/'azure/adf').rglob('*.json') if json.loads(p.read_text()) is not None}
    report={'scope':'Local data and saved forecast export recomputation; deterministic assistant stand-in; API via ASGI. No model retraining or Azure deployment.','raw_data':raw,'forecast_metrics':metrics,'assistant_summary':summarize(results),'assistant_cases':results,'api_checks':api,'adf_json_parse_checks':templates}
    (ROOT/'artifacts/offline_verification.json').write_text(json.dumps(report,indent=2,default=str)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='assistant_cases'},indent=2,default=str))
    assert all(x['passed'] for x in api.values()) and all(x['passed'] for x in results)
if __name__=='__main__': main()
