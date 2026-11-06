"""Predeclared naive-anchored small networks; v1 modules remain unchanged."""
import numpy as np
import torch
from torch import nn
from models import Preprocessor,Network,seed_all,subset,rmse

class AnchoredPreprocessor(Preprocessor):
    def fit(self,data):
        super().fit(data)
        self.stats['target']['mean']=0.0
        self.stats['target']['interpretation']='zero-centered base-relative residual; initial zero is naive'
        return self

def make_model(data,x,family,config):
    model=Network(family,config['width'],x['dense'].shape[1],data['seq'].shape[1:],x['extra'].shape[1])
    head=model.net[-1] if family=='MLP' else model.head
    nn.init.zeros_(head.weight); nn.init.zeros_(head.bias)
    return model

def train_fixed(data,family,config,seed,epochs,monitor=None,patience=15):
    seed_all(seed)
    prep=AnchoredPreprocessor().fit(data); x=prep.transform(data)
    net=make_model(data,x,family,config)
    optimizer=torch.optim.Adam(net.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    penalty=float(config['output_penalty'])
    trace=[]; best_epoch=0; stale=0
    mx=prep.transform(monitor) if monitor is not None else None
    best=rmse(monitor['y_price'],monitor['base']) if monitor is not None else float('inf')
    with torch.no_grad():
        assert torch.count_nonzero(net(x)).item()==0
        assert np.array_equal(prep.prices(net(x).numpy(),data['base']),data['base'])
    trace.append(dict(epoch=0,train_normalized_mse=float(torch.mean(x['y']**2)),anchor_penalty=0.,
                      **({'inner_tail_rmse':best} if monitor is not None else {})))
    for epoch in range(1,epochs+1):
        net.train(); optimizer.zero_grad(); pred=net(x)
        data_loss=nn.functional.mse_loss(pred,x['y']); regularizer=penalty*torch.mean(pred**2)
        loss=data_loss+regularizer; assert torch.isfinite(loss)
        loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),5.); optimizer.step()
        point=dict(epoch=epoch,train_normalized_mse=float(data_loss.detach()),
                   anchor_penalty=float(regularizer.detach()),total_loss=float(loss.detach()))
        if monitor is not None:
            net.eval()
            with torch.no_grad(): price=prep.prices(net(mx).numpy(),monitor['base'])
            score=rmse(monitor['y_price'],price); point['inner_tail_rmse']=score
            if score<best-1e-8: best=score; best_epoch=epoch; stale=0
            else: stale+=1
        trace.append(point)
        if monitor is not None and stale>=patience:break
    return net,prep,trace,best_epoch

def fit(data,family,config,seed,plan):
    selection=[]
    if len(data['date'])>=plan['early_stopping_min_train']:
        n=plan['early_stopping_tail_days']; assert len(data['date'])-n>=plan['early_stopping_min_fit_days']
        _,_,selection,epochs=train_fixed(subset(data,slice(None,-n)),family,config,seed,
            plan['max_epochs'],subset(data,slice(-n,None)),plan['patience'])
        mode='anchored_train_tail_including_epoch_zero_then_train_only_refit'
    else: epochs=plan['fixed_epochs_small_data']; mode='anchored_fixed_epochs_no_tiny_folds'
    net,prep,trace,_=train_fixed(data,family,config,seed,epochs)
    assert prep.stats['fit_dates']==data['date'].tolist()
    return net,prep,dict(epochs=epochs,mode=mode,inner_selection_trace=selection,training_trace=trace,
         parameters=sum(p.numel() for p in net.parameters()),output_penalty=config['output_penalty'],target_mean=0.)
