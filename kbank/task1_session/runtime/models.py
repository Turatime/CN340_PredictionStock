"""Small deterministic CPU networks and train-only preprocessing."""
import json
import random
import time
import numpy as np
import torch
from torch import nn

def rmse(y,p):
    return float(np.sqrt(np.mean((np.asarray(y)-np.asarray(p))**2)))

class Preprocessor:
    def fit(self,data):
        self.stats={}
        for key in ['dense','extra']:
            a=data[key].astype(float)
            means=np.nanmean(a,axis=0); means=np.nan_to_num(means)
            scales=np.nanstd(a,axis=0); scales=np.where(np.isfinite(scales)&(scales>1e-8),scales,1)
            self.stats[key]={'mean':means.tolist(),'scale':scales.tolist()}
        s=data['seq'].astype(float); mask=s[:,:,:,5]>0
        means=[]; scales=[]
        for c in range(5):
            values=s[:,:,:,c][mask]; values=values[np.isfinite(values)]
            means.append(float(values.mean())); scales.append(max(float(values.std()),1e-8))
        self.stats['seq']={'mean':means,'scale':scales}
        y=data['y_bps']; self.stats['target']={'mean':float(y.mean()),'scale':max(float(y.std()),1.)}
        self.stats['fit_dates']=data['date'].tolist()
        return self

    def transform(self,data):
        result={}
        for key in ['dense','extra']:
            a=data[key].astype(float); valid=np.isfinite(a)
            mean=np.asarray(self.stats[key]['mean']); scale=np.asarray(self.stats[key]['scale'])
            z=(np.where(valid,a,mean)-mean)/scale
            result[key]=torch.tensor(np.concatenate([z,valid.astype(float)],axis=1),dtype=torch.float32)
        s=data['seq'].astype(float).copy()
        for c in range(5):
            z=(s[:,:,:,c]-self.stats['seq']['mean'][c])/self.stats['seq']['scale'][c]
            s[:,:,:,c]=np.nan_to_num(z)
        # Unknown volume has a numeric neutral placeholder, with its own zero mask.
        s[:,:,:,4]=np.where(s[:,:,:,6]>0,s[:,:,:,4],0.)
        result['seq']=torch.tensor(s,dtype=torch.float32)
        t=self.stats['target']; result['y']=torch.tensor((data['y_bps']-t['mean'])/t['scale'],dtype=torch.float32)
        return result

    def prices(self,pred,base):
        t=self.stats['target']; bps=np.asarray(pred)*t['scale']+t['mean']
        return np.asarray(base)*(1+bps/1e4)

class Network(nn.Module):
    def __init__(self,family,width,dense_dim,seq_shape,extra_dim):
        super().__init__(); self.family=family
        if family=='MLP':
            self.net=nn.Sequential(nn.Linear(dense_dim,width),nn.ReLU(),nn.Linear(width,1))
        else:
            blocks,steps,channels=seq_shape
            kernel=15 if steps==60 else 3
            self.encoder=nn.Sequential(nn.Conv1d(channels,width,kernel,padding=kernel//2),nn.ReLU(),
                                       nn.Conv1d(width,width,1),nn.ReLU())
            self.head=nn.Linear(blocks*width+extra_dim,1)

    def forward(self,x):
        if self.family=='MLP':
            return self.net(x['dense']).squeeze(-1)
        s=x['seq']; n,b,t,c=s.shape
        z=self.encoder(s.reshape(n*b,t,c).transpose(1,2))
        mask=s[:,:,:,5].reshape(n*b,1,t)
        pooled=(z*mask).sum(-1)/mask.sum(-1).clamp(min=1)
        return self.head(torch.cat([pooled.reshape(n,-1),x['extra']],dim=1)).squeeze(-1)

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)

def subset(data,index):
    return {k:v[index] for k,v in data.items()}

def train_fixed(data,family,config,seed,epochs,monitor=None,patience=15):
    seed_all(seed)
    prep=Preprocessor().fit(data); x=prep.transform(data)
    net=Network(family,config['width'],x['dense'].shape[1],data['seq'].shape[1:],x['extra'].shape[1])
    optimizer=torch.optim.Adam(net.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    trace=[]; best=float('inf'); best_epoch=epochs; stale=0
    monitor_x=prep.transform(monitor) if monitor is not None else None
    for epoch in range(1,epochs+1):
        net.train(); optimizer.zero_grad(); pred=net(x)
        loss=nn.functional.mse_loss(pred,x['y']); assert torch.isfinite(loss)
        loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),5.); optimizer.step()
        point={'epoch':epoch,'train_normalized_mse':float(loss.detach())}
        if monitor is not None:
            net.eval()
            with torch.no_grad():
                price=prep.prices(net(monitor_x).numpy(),monitor['base'])
            score=rmse(monitor['y_price'],price); point['inner_tail_rmse']=score
            if score<best-1e-8: best=score; best_epoch=epoch; stale=0
            else: stale+=1
        trace.append(point)
        if monitor is not None and stale>=patience: break
    return net,prep,trace,best_epoch

def fit(data,family,config,seed,plan):
    selection_trace=[]
    if len(data['date'])>=plan['early_stopping_min_train']:
        n=plan['early_stopping_tail_days']; assert len(data['date'])-n>=plan['early_stopping_min_fit_days']
        # Preprocessing for this inner selection only sees its earlier training prefix.
        _,_,selection_trace,epochs=train_fixed(subset(data,slice(None,-n)),family,config,seed,
                                               plan['max_epochs'],subset(data,slice(-n,None)),plan['patience'])
        mode='chronological_train_tail_then_fresh_train_only_refit'
    else:
        epochs=plan['fixed_epochs_small_data']; mode='fixed_epochs_no_tiny_holdout'
    net,prep,trace,_=train_fixed(data,family,config,seed,epochs)
    assert prep.stats['fit_dates']==data['date'].tolist()
    return net,prep,dict(epochs=epochs,mode=mode,inner_selection_trace=selection_trace,training_trace=trace,
                         parameters=sum(p.numel() for p in net.parameters()))

def predict(net,prep,data):
    net.eval()
    with torch.no_grad():
        return prep.prices(net(prep.transform(data)).numpy(),data['base'])
