import json
import os
import re
import sqlite3
import sys
from decimal import Decimal as D, ROUND_HALF_UP
from pathlib import Path
from mcp.server import MCPServer

store, erp, rules = [MCPServer(n) for n in ('invoice_store','erp_db','ap_rules')]


def rows(sql, *args):
    uri = Path(os.getenv('DATA_DB','data/demo.db')).resolve().as_uri()
    with sqlite3.connect(uri+'?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        return [dict(r) for r in db.execute(sql,args)]


@store.tool()
def invoice_list(query: str = '') -> str:
    """index: resolve invoice IDs, numbers, vendor names and references."""
    return json.dumps([r for r in rows('select i.*,v.name from invoices i left join vendors v using(vendor_id)')
                       if query.casefold() in str(r).casefold()])


@store.tool()
def invoice_get_text(invoice_id: str) -> str:
    """scan: retrieve raw invoice and authoritative registration metadata."""
    root = Path(os.getenv('DOCS_DIR','data/docs')).resolve()
    path = (root / (invoice_id+'.txt')).resolve()
    records = rows('select * from invoices where invoice_id=?',invoice_id)
    if path.parent != root or not path.is_file() or len(records)!=1:
        return 'null'
    return json.dumps(dict(records[0], text=path.read_text(encoding='utf8')),ensure_ascii=False)


@store.tool()
def vendor_search(vendor_id: str) -> str:
    """supplier: retrieve vendor registration and blocked flag."""
    return json.dumps(rows('select * from vendors where vendor_id=?',vendor_id))


@erp.tool()
def po_get(po_id: str) -> str:
    """order: verify purchase order and supplier."""
    return json.dumps(rows('select * from pos where po_id=?',po_id))


@erp.tool()
def po_lines(po_id: str) -> str:
    """prices: retrieve ordered items and unit prices."""
    return json.dumps(rows('select * from po_lines where po_id=?',po_id))


@erp.tool()
def grn_by_po(po_id: str) -> str:
    """receipts: find all GRNs for this order."""
    return json.dumps(rows('select * from grns where po_id=?',po_id))


@erp.tool()
def grn_lines(grn_id: str) -> str:
    """quantities: retrieve received quantities per PO line."""
    return json.dumps(rows('select * from grn_lines where grn_id=?',grn_id))


alphabet = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'


def checksum(body):
    total = 0
    for i, c in enumerate(body):
        a,b = divmod(alphabet.index(c)*(1+i%2),36)
        total += a+b
    return alphabet[-total%36]


@rules.tool()
def validate_gstin(gstin: str) -> str:
    """validity: verify GSTIN format and base-36 checksum."""
    s = gstin.strip().upper()
    return json.dumps(bool(re.fullmatch(r'(?:0[1-9]|[12][0-9]|3[0-8]|97|99)[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]',s)
                           and checksum(s[:-1])==s[-1]))


@rules.tool()
def check_line_tolerance(lines: list[dict]) -> str:
    """settlement: check price and quantity and compute capped taxable amounts."""
    codes = set()
    total = D(0)
    for line in lines:
        q,p,r,u,t = [D(str(line[k])) for k in ('qty','price','received','po_price','rate')]
        if min(q,p,r,u,t)<0 or t>100:
            raise ValueError('Invalid quantity, price or rate')
        if abs(p-u)>u*D('.02'):
            codes.add('E01')
        if q>r:
            codes.add('E02')
        total += min(q,r)*min(p,u)*(1+t/100)
    return json.dumps(dict(codes=sorted(codes),total=str(total)))


@rules.tool()
def classify_exception(invoice_id: str, vendor: dict, tax_type: str, validity: bool,
                       settlement: dict, has_po: bool, has_grn: bool) -> str:
    """decision: apply tax, duplicate and hold rules and return final answer."""
    codes = set(settlement['codes'])
    if not has_grn:
        codes.add('E03')
    if tax_type != ('CGST_SGST' if str(vendor['state_code'])=='27' else 'IGST'):
        codes.add('E04')
    if not validity:
        codes.add('E05')
    if rows('''select 1 from invoices a join invoices b using(vendor_id,invoice_no,fy)
               where a.invoice_id=? and a.invoice_id<>b.invoice_id''',invoice_id):
        codes.add('E06')
    if int(vendor['blocked']):
        codes.add('E07')
    hold = codes.intersection(['E03','E05','E06','E07'])
    status = 'not_matched' if not (has_po and has_grn) else (
        'partial' if codes & {'E01','E02'} else 'matched')
    reasons = ['Price outside tolerance','Quantity exceeds receipts','No GRN',
               'Wrong tax type','Invalid GSTIN','Duplicate invoice','Blocked vendor']
    note = '. '.join(c+' '+reasons[int(c[1:])-1] for c in sorted(codes))
    amount = D(0) if hold else D(settlement['total'])
    return json.dumps(dict(match_status=status,exception_codes=sorted(codes),
        payable_amount_inr=float(amount.quantize(D('.01'),rounding=ROUND_HALF_UP)),
        tax_type=tax_type,gstin_valid=validity,exception_note=note or 'All checks passed.'))


if __name__=='__main__':
    {'invoice_store':store,'erp_db':erp,'ap_rules':rules}[sys.argv[1]].run()
