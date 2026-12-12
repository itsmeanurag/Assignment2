import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, AsyncMock
from app import run


class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_missing_reference_takes_priority_over_vendor(self):
        case = run.Case({},io.StringIO())
        case.choose = AsyncMock()
        case.use = AsyncMock(return_value=[dict(invoice_id='INV-32',invoice_no='BILL/32',
                                               name='Apex',vendor_id='V32')])
        with patch.object(run,'MODEL','test-model'):
            with self.assertRaisesRegex(ValueError,'INV-808 was not found'):
                await case.identify('Check inv-808 from Apex')
            with self.assertRaises(run.Unclear):
                await case.identify('Check INV-32 or INV-808')

    async def test_retry(self):
        session = AsyncMock()
        session.call_tool.side_effect = TimeoutError('simulated outage')
        case = run.Case({'lookup': (session,'index: test',{})},io.StringIO())
        case.selection = {'index':'lookup'}
        with self.assertRaisesRegex(RuntimeError,'failed twice'):
            await case.use('index')
        self.assertEqual(session.call_tool.await_count,2)
        session.call_tool.side_effect = None
        session.call_tool.return_value.is_error = False
        session.call_tool.return_value.content = [type('Text',(),{'text':'[]'})()]
        self.assertEqual(await case.use('index'),[])

    async def test_model_contract(self):
        # Simulate provider responses while dispatching real MCP calls.
        replies = iter([
            {'tools':['invoice_list']},
            {'status':'answered','invoice_id':'INV-001'},
            {'tools':['vendor_search','invoice_get_text']},
            {'tools':['po_get','grn_by_po','grn_lines','po_lines']},
            {'tools':['check_line_tolerance','validate_gstin','classify_exception']}
        ])
        async def post(client,url,**kw):
            self.assertTrue(url.endswith('/chat/completions'))
            self.assertEqual(kw['json']['model'],'test-model')
            payload = {'choices':[{'message':{'content':json.dumps(next(replies))}}]}
            return run.httpx.Response(200,json=payload,request=run.httpx.Request('POST',url))
        with tempfile.TemporaryDirectory() as tmp, patch.object(run,'MODEL','test-model'), patch.object(run.httpx.AsyncClient,'post',post):
            root = Path(tmp)
            source = root/'input'
            source.write_text('{"case_id":"demo","input":{"text":"Match INV-001"}}')
            await run.run(source,root)
            result = json.loads((root/'results.jsonl').read_text())
            self.assertEqual(result['status'],'answered',result)
            self.assertEqual(result['final_answer']['payable_amount_inr'],7080)
            self.assertEqual(json.loads((root/'traces/demo.jsonl').read_text().splitlines()[-1])['args']['llm_calls'],5)
