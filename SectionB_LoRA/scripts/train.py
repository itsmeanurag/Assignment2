from predict import load,prompt,rows
import torch,random,json,os
from peft import LoraConfig,get_peft_model
from transformers import set_seed
from tqdm import trange
import matplotlib.pyplot as plt
assert torch.cuda.is_available()
assert len(rows('results/predictions/base.raw'))==len(rows('data/test.jsonl'))
set_seed(42)
t,m=load()
m.config.use_cache=False
m=get_peft_model(m,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.0,bias='none',task_type='CAUSAL_LM',
    target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))
m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
m.enable_input_require_grads()
m.print_trainable_parameters()
params=[p for p in m.parameters() if p.requires_grad]
for p in params: p.data=p.data.float()
opt=torch.optim.AdamW(params,lr=1e-4)
scaler=torch.amp.GradScaler('cuda',init_scale=1024)
def encode(row):
    x=t.encode(prompt(t,row['input']),add_special_tokens=False)
    y=t.encode(json.dumps(row['output'],ensure_ascii=False,separators=(',',':')),add_special_tokens=False)+[t.eos_token_id]
    return x+y,[-100]*len(x)+y
train=list(map(encode,rows('data/train.jsonl')))
val=list(map(encode,rows('data/validation.jsonl')))
random.shuffle(train)
batch=int(os.getenv('MICROBATCH','2'))
def loss(group):
    n=max(len(x) for x,y in group)
    def pad(i,value):
        return torch.tensor([z[i]+[value]*(n-len(z[i])) for z in group],device='cuda')
    x=pad(0,t.pad_token_id)
    mask=torch.tensor([[1]*len(a)+[0]*(n-len(a)) for a,b in group],device='cuda')
    with torch.autocast('cuda',dtype=torch.float16):
        return m(input_ids=x,attention_mask=mask,labels=pad(1,-100),use_cache=False).loss
history=[]
m.train()
for i in trange(0,len(train),8):
    group=train[i:i+8]
    opt.zero_grad(set_to_none=True)
    total=0
    for j in range(0,len(group),batch):
        part=group[j:j+batch]
        l=loss(part)*len(part)/len(group)
        if not torch.isfinite(l): raise ArithmeticError('Nonfinite loss')
        scaler.scale(l).backward()
        total+=l.item()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(params,1.)
    scaler.step(opt)
    scaler.update()
    history.append(total)
    if len(history)%50==0: m.save_pretrained('partial_adapter')
m.save_pretrained('adapter')
plt.plot(range(1,len(history)+1),history,lw=1)
plt.xlabel('Update attempt')
plt.ylabel('Training loss (answer tokens)')
plt.tight_layout()
plt.savefig('results/training/loss.png',dpi=150)
json.dump(history,open('results/training/loss.json','w'))
m.eval()
with torch.no_grad():
    score=sum(loss(val[i:i+batch]).item()*len(val[i:i+batch]) for i in range(0,len(val),batch))/len(val)
print('Validation loss',score)
json.dump(score,open('results/training/validation_loss.json','w'))
