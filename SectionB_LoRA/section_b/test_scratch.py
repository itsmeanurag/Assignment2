import torch
from section_b.scratch import LoRALinear

def test_layer():
    torch.manual_seed(4)
    for bias in (True,False):
        b=torch.nn.Linear(7,5,bias=bias)
        w=b.weight.detach().clone()
        m=LoRALinear(b,3,7)
        x=torch.randn(2,4,7)
        A,B=m.lora_A,m.lora_B
        assert A.shape==(3,7) and B.shape==(5,3)
        assert A.count_nonzero() and not B.count_nonzero()
        assert all(not t.requires_grad for t in b.parameters())
        assert torch.equal(m(x),b(x))
        with torch.no_grad(): B.normal_()
        delta=(7/3)*(B@A)
        expected=b(x)+x@delta.T
        m(x).sum().backward()
        assert A.grad.abs().sum()>0 and B.grad.abs().sum()>0 and b.weight.grad is None
        for action,weight in [(None,w),(m.merge,w+delta),(m.merge,w+delta),(m.unmerge,w),(m.unmerge,w)]:
            if action: action()
            torch.testing.assert_close(b.weight,weight,atol=1e-5,rtol=0)
            torch.testing.assert_close(m(x),expected,atol=1e-5,rtol=0)

if __name__=='__main__':
    test_layer()
    print('LoRA tests passed')
