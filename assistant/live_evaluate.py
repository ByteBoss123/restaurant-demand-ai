"""Run the existing assistant against the provisioned Azure v1 endpoint.
Checkpoint after every case. No offline fallback or fabricated responses.
"""
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from rda.service import ForecastService
from agent import Assistant
from evaluate import score, summarize


def main():
    from openai import OpenAI
    forecast = ROOT / 'tableau/forecast_next_39_days.csv'
    case_path = ROOT / 'assistant/eval_set.jsonl'
    cases = [json.loads(line) for line in case_path.read_text().splitlines() if line.strip()]
    assert len(cases) == 50 and len({c['id'] for c in cases}) == 50
    svc = ForecastService(forecast)
    endpoint = os.environ['AZURE_OPENAI_ENDPOINT'].rstrip('/')
    deployment = os.environ['AZURE_OPENAI_DEPLOYMENT']
    fingerprint = hashlib.sha256(b'\0'.join([forecast.read_bytes(), case_path.read_bytes(), (ROOT/'assistant/agent.py').read_bytes(), (ROOT/'assistant/evaluate.py').read_bytes(), Path(__file__).read_bytes()])).hexdigest()
    identity = {'endpoint_host': endpoint.split('//')[-1], 'deployment': deployment, 'input_sha256': fingerprint, 'mode': 'live_azure_v1_local_forecast_csv'}
    output = ROOT / 'artifacts/live_evaluation.json'
    results = []
    if output.exists():
        old = json.loads(output.read_text(encoding='utf-8'))
        if old['configuration'] != identity:
            raise SystemExit('Existing checkpoint belongs to a different configuration. Rename it before a fresh run.')
        results = old['results']
    done = {r['id'] for r in results}
    def checkpoint():
        report = {'configuration': identity, 'updated_utc': datetime.now(timezone.utc).isoformat(), 'expected_cases': len(cases), 'complete': len(results) == len(cases), 'summary': summarize(results) if results else None, 'results': results}
        tmp = output.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, indent=2, default=str), encoding='utf-8')
        tmp.replace(output)
    checkpoint()
    if len(done) == len(cases):
        print('All cases already completed:', json.dumps(summarize(results), indent=2)); return
    client = OpenAI(base_url=endpoint+'/openai/v1/', api_key=os.environ['AZURE_OPENAI_API_KEY'], timeout=45, max_retries=4)
    # Keep response size bounded; use the same assistant and tool implementation.
    class BoundedCompletions:
        def create(self, **kw):
            return client.chat.completions.create(max_tokens=180, **kw)
    from types import SimpleNamespace
    adapter = SimpleNamespace(chat=SimpleNamespace(completions=BoundedCompletions()))
    assistant = Assistant(svc, client=adapter, deployment=deployment)
    for c in cases:
        if c['id'] in done: continue
        started = time.monotonic()
        try:
            out = assistant.ask(c['question'])
        except Exception as e:
            print(f'Stopped on {c["id"]}: {type(e).__name__}; HTTP status {getattr(e,"status_code", "unknown")}. Re-run to resume. No failed API request counted as a completed evaluation.', file=sys.stderr)
            return 1
        result = {**score(c,out), 'question': c['question'], 'answer':out['answer'], 'tool_calls':out['tool_calls'], 'elapsed_seconds': round(time.monotonic()-started,3)}
        results.append(result); checkpoint()
        print(f'{len(results)}/{len(cases)} {c["id"]}: {"PASS" if result["passed"] else "FAIL"}', flush=True)
        time.sleep(1)
    print(json.dumps(summarize(results), indent=2))
    print('Saved:', output)
    return 0

if __name__ == '__main__':
    sys.exit(main())
