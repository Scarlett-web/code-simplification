"""Restore the paired classifier using config + checkpoint, without base weights."""

import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'

import torch
from torch import nn
from transformers import AutoConfig, AutoModel, T5EncoderModel


class FrozenPairClassifier(nn.Module):
    def __init__(self,name,config_dir):
        super().__init__()
        config=AutoConfig.from_pretrained(str(config_dir),local_files_only=True)
        self.encoder=AutoModel.from_config(config) if name=='codebert' else T5EncoderModel(config)
        self.classifier=nn.Linear(config.hidden_size if name=='codebert' else config.d_model,2)

    def forward(self,input_ids,attention_mask):
        hidden=self.encoder(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state
        mask=attention_mask.unsqueeze(-1)
        return self.classifier((hidden*mask).sum(1)/mask.sum(1).clamp_min(1))


def load_frozen(name,checkpoint,config_dir,device='cpu'):
    model=FrozenPairClassifier(name,config_dir)
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if state['model']!=name:raise ValueError('Checkpoint model mismatch')
    model.load_state_dict(state['state_dict'],strict=True)
    model.checkpoint_epoch=state['epoch']
    return model.to(device).eval()
