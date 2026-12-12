import json, random, datetime, string, pathlib
R=random.Random(173)
pick=R.choice
docs=dict(tax_invoice='कर चालान',proforma_invoice='प्रोफार्मा इनवॉइस',credit_note='क्रेडिट नोट',debit_note='डेबिट नोट',delivery_challan='डिलीवरी चालान',bill_of_supply='आपूर्ति बिल')
payments=dict(neft='एनईएफटी',rtgs='आरटीजीएस',upi='यूपीआई',cheque='चेक',cash='नकद',credit='उधार')
def identifier(state):
    letters=string.ascii_uppercase
    alpha=lambda n: ''.join(R.choices(letters,k=n))
    stem=state+alpha(3)+'P'+alpha(1)+str(R.randint(1000,9999))+alpha(1)+'1Z'
    digits=string.digits+letters
    products=[digits.index(c)*(1+i%2) for i,c in enumerate(stem)]
    return stem+digits[-sum(x//36+x%36 for x in products)%36]
def money(n):
    whole,part=divmod(n,100)
    s=str(whole)
    if R.random()<.5: return f'{whole:,}.{part:02}'
    tail=s[-3:]
    s=s[:-3]
    while s:
        tail=s[-2:]+','+tail
        s=s[:-2]
    return tail+f'.{part:02}'
def label(options):
    t=pick(options.split('|'))
    return t+pick([' : ',' - ','  ',' | '])
def bilingual(mapping,key):
    a=key.replace('_',' ').upper()
    b=mapping[key]
    return pick([a,b,a+' / '+b])
notes="""माल प्राप्त करने से पहले पैकेट की संख्या और स्थिति की जाँच करें।
Please quote the reference number in all correspondence with our accounts department.
Any shortage in quantity must be reported within two working days of receipt.
Goods once dispatched travel at the risk of the consignee unless otherwise agreed.
यह दस्तावेज़ कंप्यूटर द्वारा जारी किया गया है और हस्ताक्षर आवश्यक नहीं हैं।
Please retain this copy for your records and confirm receipt by return mail.
सभी विवाद स्थानीय न्यायालय के अधिकार क्षेत्र के अधीन होंगे।
Packing details are provided on the reverse side of the transport copy.
कृपया भुगतान करते समय संबंधित दस्तावेज़ का क्रमांक अवश्य लिखें।
For enquiries about dispatch contact the warehouse manager during normal office hours.
सामान की वापसी के लिए मूल प्रति साथ लाना अनिवार्य है।
The recipient should verify the description against the purchase order before unloading.
Terms agreed in the original purchase order apply to this consignment.""".splitlines()
names='Aarav Meera Narmada Kaveri Tulsi Udaan BluePeak Krishna Ganga Ashoka Surya Bharat Aditi Veer Tara Asha Sagar Lotus Vikas Shakti Jaya Raj Neel Prakash Nitya Veda Amar Riya Om Maya Anmol Ekta Indus Vayu Deepak Jyoti Ravi Lakshmi Dev Vidya'.split()
vendors=[a+' '+b for a in names for b in ['Steel Works','Trading Co.','Fabrics','Agro Products','Electronics Pvt Ltd','& Sons','Stationery','Industrial Supplies','Packaging LLP','Medical Stores']]
R.shuffle(vendors)
cities=dict(zip(['27','07','24','09','29','33'],['Pune','Delhi','Surat','Noida','Mysuru','Chennai']))
registry={}
for v in vendors:
    state=pick(list(cities))
    registry[v]=(identifier(state),cities[state])
def example(pool,i):
    v=pick(pool)
    g,city=registry[v]
    d=pick(list(docs))
    p=pick(list(payments))
    date=datetime.date(2023,1,1)+datetime.timedelta(days=R.randrange(1095))
    amt=R.randint(12000,99999999)
    buyer=pick(['Orchid Retail','Suman Stores','Kapoor Distributors','Anand Depot','Milan Enterprises'])
    lines=[f'ग्राहक / Bill To: {buyer} | Buyer GSTIN: {identifier("07")}',
           f'Ref No. {city[:2].upper()}/{R.randrange(10000,99999)}   Dispatch from {city} Industrial Area, Block {R.randrange(1,40)}',
           f'PO Date: {date-datetime.timedelta(days=12):%d/%m/%Y}  |  Taxable value INR {money(amt*100//118)}',
           pick(['मूल प्रति / Orlginal for Recipient','प्राप्तकर्ता प्रति  Page 0l of 02','कार्यालय प्रति | Duplicatc for Transporter'])]
    fields=[
    ('doc_type',d,bilingual(docs,d)),
    ('payment_mode',p,label('Payment mode|भुगतान का तरीका|Payrnent via|Mode of payment|भुगतान माध्यम')+bilingual(payments,p)),
    ('vendor_name',v,label('Seller|Supplier|विक्रेता|Sold by|Suppller|आपूर्तिकर्ता')+v),
    ('gstin',g,label('Supplier GSTIN|विक्रेता GSTIN|Seller GSTlN|GSTIN of supplier')+g),
    ('invoice_date',date.isoformat(),label('Issue date|बिल दिनांक|Invoice Dt.|lnvoice Date|जारी तिथि')+date.strftime(pick(['%d/%m/%Y','%d-%m-%Y','%Y-%m-%d','%d %b %Y','%d.%m.%Y']))),
    ('total_inr',amt/100,label('Grand Total|कुल राशि|Net Payable|देय राशि|T0tal Amount')+pick(['₹ ','INR ','Rs. '])+money(amt))]
    out={}
    for key,val,line in fields:
        out[key]=None if R.random()<.16 else val
        if out[key] is not None: lines.append(line)
    R.shuffle(lines)
    target=R.randint(80,158)
    for note in R.sample(notes,len(notes)):
        if len(' '.join(lines).split())>=target: break
        lines.append(note)
    return dict(id=i,input=pick(['\n','\n','  ||  ']).join(lines),output=out)
pathlib.Path('data').mkdir(exist_ok=True)
seen=set()
for split,n,pool in [('train',1500,vendors[:300]),('validation',200,vendors[300:350]),('test',200,vendors[350:])]:
    rows=[example(pool,f'{split}-{j:04}') for j in range(n)]
    with open(f'data/{split}.jsonl','w') as f:
        for row in rows:
            s=row['input']
            assert 80<=len(s.split())<=200 and s not in seen
            seen.add(s)
            print(json.dumps(row,ensure_ascii=False),file=f)
    print(split,n,'missing:',{k:sum(x['output'][k] is None for x in rows) for k in rows[0]['output']})
