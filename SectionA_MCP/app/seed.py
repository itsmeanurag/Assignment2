import sqlite3
from pathlib import Path
from app.server import checksum

root = Path('data')
(root/'docs').mkdir(parents=True,exist_ok=True)
db = sqlite3.connect(':memory:')
db.executescript("""
create table vendors(vendor_id text primary key,name text,gstin text,state_code text,blocked integer);
create table pos(po_id text primary key,vendor_id text);
create table po_lines(po_id text,line_no integer,item text,qty integer,unit_price_inr real);
create table grns(grn_id text primary key,po_id text);
create table grn_lines(grn_id text,line_no integer,qty_received integer);
create table invoices(invoice_id text primary key,vendor_id text,invoice_no text,fy text,status text);
""")
for i in range(1,41):
    n = f'{i:03}'
    v = 7 if i==37 else i
    vendor = f'V{v:03}'
    state = '27' if v%2 else '29'
    body = state+f'ABCDE{v:04}F1Z'
    gst = body+checksum(body)
    if i in (6,13):
        gst = body+'!'
    if i!=37:
        db.execute('insert into vendors values(?,?,?,?,?)',
                   (vendor,f'Forge Works {v}',gst,state,int(i in (8,13))))
    po,grn,inv = 'PO-'+n,'GRN-'+n,'INV-'+n
    number = f'BILL/{v:03}'
    db.execute("insert into invoices values(?,?,?,'2026-27','pending')",(inv,vendor,number))
    if i!=15:
        db.execute('insert into pos values(?,?)',(po,vendor))
    ids = [] if i in (4,15) else ([grn,grn+'B'] if i==14 else [grn])
    for gid in ids:
        db.execute('insert into grns values(?,?)',(gid,po))
    hindi = i%3==0
    local = (state=='27') != (i in (5,12))
    lines = ['*** VRIDHI   /   '+('चालान' if hindi else 'TAX INVOICE')+' # '+number,
             ('क्रय आदेश : ' if hindi else 'PO # ')+po+'    GSTIN : '+gst,
             'क्रम | पार्ट | मात्रा | दर' if hindi else 'Ln | Part | Qty | INR/unit']
    for k,item in enumerate(['Rotor','Bush','Clamp','Nut','Stud','Pin'],1):
        if i!=15:
            db.execute('insert into po_lines values(?,?,?,?,?)',(po,k,item,10,100))
        for gid in ids:
            qty = 5 if i==14 else (7 if i in (3,9,13) and k==1 else 10)
            db.execute('insert into grn_lines values(?,?,?)',(gid,k,qty))
        price = {2:105,9:90,10:102,11:98,12:97,13:110,16:100.01}.get(i,100) if k==1 else 100
        lines.append(f' {k} | {item}   | 10 | {price}')
    lines.append('CGST: 9%   SGST: 9%' if local else 'IGST = 18%')
    if i>17:
        lines.insert(1,'   // copy  ..   भुगतान   •  scanned     ')
        lines = [line.replace(' | ', '  |  ').replace('GSTIN :','GSTIN  #') for line in lines]
    if i==17:
        lines.pop()
    (root/'docs'/f'{inv}.txt').write_text('\n'.join(lines),encoding='utf8')
db.commit()
with sqlite3.connect(root/'demo.db') as dst:
    db.backup(dst)
