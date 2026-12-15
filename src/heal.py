import numpy as np
import itertools
from scipy.optimize import linear_sum_assignment

def representations():
    xyz=np.loadtxt('files/geometry.xyz',skiprows=2,usecols=(1,2,3))
    coeff=np.load('files/mo_coeff.npy')[:,6:]
    dual=coeff.T@np.load('files/ovlp.npy')
    quad=np.zeros((5,3,3))
    quad[0,0,1]=quad[1,1,2]=quad[3,0,2]=1
    quad+=quad.transpose(0,2,1)
    quad[2]=np.diag([-1,-1,2])/np.sqrt(3)
    quad[4]=np.diag([1,-1,0])
    for mirror in (False,True):
        for angle in np.deg2rad([0,120,240]):
            cosine,sine=np.cos(angle),np.sin(angle)
            rot=np.array([[cosine,-sine,0],[sine,cosine,0],[0,0,1]])@np.diag([1,-1 if mirror else 1,1])
            perm=np.linalg.norm((xyz@rot.T)[:,None]-xyz,axis=2).argmin(1)
            trans=np.zeros_like(coeff)
            dmat=quad.reshape(5,9)@(rot@quad@rot.T).reshape(5,9).T/2
            for src,dst in enumerate(perm):
                first,last=(14*src,14*dst) if src<6 else (84+5*(src-6),84+5*(dst-6))
                width=3 if src<6 else 2
                trans[last:last+width]=coeff[first:first+width]
                for shift in ([3,6] if src<6 else [2]):
                    trans[last+shift:last+shift+3]=rot@coeff[first+shift:first+shift+3]
                if src<6:trans[last+9:last+14]=dmat@coeff[first+9:first+14]
            yield dual@trans

def project(mat,seed=0):
    group=np.stack(list(representations()))
    overlaps=mat.T@group@mat
    action=np.zeros_like(overlaps)
    for overlap,op in zip(overlaps,action):
        rows,cols=linear_sum_assignment(-abs(overlap))
        op[rows,cols]=np.sign(overlap[rows,cols])
    block=np.array([37,38,43,47,56,65])
    local=overlaps[:,block][:,:,block]
    rotation=np.roll(np.eye(3),1,axis=0)
    triplet=np.stack([np.linalg.matrix_power(rotation,power)@flip for flip in [np.eye(3),-np.eye(3)[[0,2,1]]] for power in range(3)])
    template=np.kron(np.eye(2),triplet)
    signs=np.array(list(itertools.product([-1,1],repeat=5)))
    signs=np.column_stack([np.ones(len(signs)),signs])
    scores=[]
    for perm in itertools.permutations(range(6)):
        candidate=template[:,perm,:][:,:,perm]
        products=(candidate*local).sum(0)
        values=((signs@products)*signs).sum(1)
        sign=signs[values.argmax()]
        scores.append((values.max(),candidate*sign[:,None]*sign))
    action[:,block[:,None],block]=max(scores,key=lambda pair:pair[0])[1]
    assert all(any(np.array_equal(prod,item) for item in action) for prod in (action[:,None]@action).reshape(-1,108,108))
    images=group@mat@action.transpose(0,2,1)
    avg=images.mean(0)
    if seed:
        orbit=np.argmax(abs(action),axis=1)
        random=np.random.default_rng(seed)
        for idx in random.permutation(108):
            for image,dst in zip(images,orbit[:,idx]):
                avg[:,dst]=image[:,dst]
        avg=(group@avg@action.transpose(0,2,1)).mean(0)
    left,spectrum,right=np.linalg.svd(avg)
    result=left@right
    print('min singular',spectrum.min(),'match',abs(result.T@group@result).max(1).min(),'shift',np.linalg.norm(mat-result))
    return result

if __name__=='__main__':
    import json
    mat=np.load(json.load(open('out/NEW_BEST.json'))['path'])['U']
    project(mat)
    for op in representations():
        overlap=mat.T@op@mat
        print([(int(idx),np.argsort(-abs(overlap[:,idx]))[:3].tolist(),np.round(np.sort(abs(overlap[:,idx]))[-3:],3).tolist()) for idx in np.where(abs(overlap).max(0)<.99)[0]])
