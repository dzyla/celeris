# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Independent, tiny-box FP64 direct-DFT oracle. Deliberately not a production projector.

Input volume is real (z,y,x), rotation maps volume to image, frequency pairs are integer
(kx,ky) in cycles/box and shifts are pixels. Forward spectra have the app's forward-FFT
image units. All calculations here run explicitly on CPU in double precision.
"""
import torch


def matrix(box, rotations, frequencies, shifts=None, ctf=None):
    A = torch.as_tensor(rotations, dtype=torch.float64, device="cpu")
    k = torch.as_tensor(frequencies, dtype=torch.float64, device="cpu")
    r = torch.arange(box, dtype=torch.float64) - box//2
    z,y,x = torch.meshgrid(r,r,r,indexing="ij")
    xyz = torch.stack([x.flatten(),y.flatten(),z.flatten()],1)
    k3 = torch.cat([k,torch.zeros(len(k),1,dtype=torch.float64)],1)
    q = torch.einsum("fi,nij->nfj",k3,A)
    H = torch.exp(-2j*torch.pi*torch.einsum("nfj,vj->nfv",q,xyz)/box) / box**2
    # Centered real coordinates (centre box//2, odd boxes too) back to the standard, unshifted 2D FFT.
    H = H * torch.exp(-2j*torch.pi*k.sum(1)*(box//2)/box)[None,:,None]
    if shifts is not None:
        t = torch.as_tensor(shifts,dtype=torch.float64,device="cpu")
        H = H * torch.exp(-2j*torch.pi*(t @ k.T)/box)[:,:,None]
    if ctf is not None:
        H = H * torch.as_tensor(ctf,dtype=torch.float64,device="cpu")[:,:,None]
    return H


def forward(v, rotations, frequencies, shifts=None, ctf=None):
    v = v.to(device="cpu",dtype=torch.float64)
    return matrix(v.shape[0],rotations,frequencies,shifts,ctf) @ v.flatten().to(torch.complex128)


def adjoint(y, box, rotations, frequencies, weights=None, shifts=None, ctf=None):
    H = matrix(box,rotations,frequencies,shifts,ctf)
    y = y.to(device="cpu",dtype=torch.complex128)
    if weights is not None:
        y = y * torch.as_tensor(weights,dtype=torch.float64,device="cpu")
    return torch.einsum("nfv,nf->v",H.conj(),y).real.reshape(box,box,box)
