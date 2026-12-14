# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A first operator-truth layer: independent direct DFT, adjoint and derivatives.

The FP64 mathematical oracle runs on CPU. Production Volume checks use gpu.default()
(CUDA when available/requested); no new interpolation kernel or production solver is enabled.
"""
import torch

from celeris import abinitio as ab, gpu
from projection_oracle import forward, adjoint


def _frequencies(b):
    ky=torch.fft.fftfreq(b,dtype=torch.float64)*b
    kx=torch.fft.rfftfreq(b,dtype=torch.float64)*b
    y,x=torch.meshgrid(ky,kx,indexing="ij")
    return torch.stack([x.flatten(),y.flatten()],1)


def test_direct_dft_identity_including_nyquist():
    b=8
    g=torch.Generator().manual_seed(13)
    v=torch.randn(b,b,b,generator=g,dtype=torch.float64)
    out=forward(v,torch.eye(3)[None],_frequencies(b)).reshape(b,b//2+1)
    expected=torch.fft.rfft2(v.sum(0),norm="forward")
    assert torch.allclose(out,expected,atol=2e-13,rtol=2e-13)


def test_direct_adjoint_with_shift_ctf_and_hermitian_measure():
    b=8
    g=torch.Generator().manual_seed(19)
    v=torch.randn(b,b,b,generator=g,dtype=torch.float64)
    axis=torch.tensor([[0.,-.12,.07],[.12,0.,-.2],[-.07,.2,0.]],dtype=torch.float64)
    A=torch.stack([torch.eye(3,dtype=torch.float64),torch.linalg.matrix_exp(axis)])
    k=_frequencies(b)
    t=torch.tensor([[.3,-.2],[-.5,.7]],dtype=torch.float64)
    ctf=torch.randn(2,len(k),generator=g,dtype=torch.float64)
    y=torch.randn(2,len(k),generator=g,dtype=torch.complex128)
    w=torch.where((k[:,0]==0)|(k[:,0]==b//2),1.,2.)
    projected=forward(v,A,k,t,ctf)
    lhs=(projected.conj()*y*w).real.sum()
    rhs=(v*adjoint(y,b,A,k,w,t,ctf)).sum()
    assert torch.allclose(lhs,rhs,atol=1e-11,rtol=1e-11)
    # A broken adjoint (wrong shift sign) must be detected by the same oracle comparison.
    wrong=(v*adjoint(y,b,A,k,w,-t,ctf)).sum()
    assert abs(float(lhs-wrong))>1e-3


def test_pose_and_shift_gradient_against_finite_difference():
    b=8
    g=torch.Generator().manual_seed(23)
    v=torch.randn(b,b,b,generator=g,dtype=torch.float64)
    k=_frequencies(b)[:18]
    target=torch.randn(1,len(k),generator=g,dtype=torch.complex128)
    p=torch.tensor([.08,-.13,.11,.3,-.4],dtype=torch.float64,requires_grad=True)
    def objective(q):
        x,y,z=q[:3]
        o=x*0
        skew=torch.stack([o,-z,y,z,o,-x,-y,x,o]).reshape(3,3)
        prediction=forward(v,torch.linalg.matrix_exp(skew)[None],k,q[3:][None])
        return (prediction-target).abs().square().sum()
    grad=torch.autograd.grad(objective(p),p)[0]
    eps=1e-6
    finite=[]
    for i in range(len(p)):
        d=torch.zeros_like(p);d[i]=eps
        finite.append((objective(p.detach()+d)-objective(p.detach()-d))/(2*eps))
    assert torch.allclose(grad,torch.stack(finite),atol=2e-8,rtol=2e-6)


def test_production_projection_matches_oracle_on_fft_lattice():
    b=8
    g=torch.Generator().manual_seed(29)
    v=torch.randn(b,b,b,generator=g)
    A=torch.stack([torch.eye(3),torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])])
    k=_frequencies(b)
    # Stay inside the sphere/planes represented by the production padded Fourier grid.
    keep=k.square().sum(1)<(b/2-1)**2
    exact=forward(v,A,k[keep])
    V=ab.Volume(b,gpu.default(),pad=2)
    V.set_real(v)
    projected=V.project(A.to(gpu.default())).reshape(2,-1)[:,keep.to(gpu.default())].cpu().to(torch.complex128)
    assert torch.allclose(projected,exact,atol=2e-6,rtol=2e-5)
