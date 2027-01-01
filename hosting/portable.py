"""Fixed, non-scriptable contract for trusted single-file ONNX text models."""
import json,re,os
import numpy as np
from tokenizers import Tokenizer
import onnxruntime as ort

class TextModel:
    def __init__(self,folder,name,version):
        cfg=json.loads((folder/'config.json').read_text('utf8'))
        task=cfg['task']
        if task not in ('classification','token-classification','embedding'):
            raise ValueError('Unsupported ONNX task')
        self.labels=cfg.get('labels',[])
        if task!='embedding' and (not isinstance(self.labels,list) or not 2<=len(self.labels)<=256
                or len(set(self.labels))!=len(self.labels)
                or not all(isinstance(s,str) and re.fullmatch(r'[\w -]{1,70}',s) for s in self.labels)):
            raise ValueError('Invalid labels')
        if task=='token-classification' and 'O' not in self.labels:raise ValueError('BIO labels required')
        self.task=task
        self.cfg={'model':name,'version':version,'task':task}
        self.limit=cfg.get('max_length',512)
        if type(self.limit)!=int or not 8<=self.limit<=4096:raise ValueError('Invalid max_length')
        self.tokenizer=Tokenizer.from_file(str(folder/'tokenizer.json'))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        options=ort.SessionOptions()
        options.inter_op_num_threads=1
        options.intra_op_num_threads=int(os.environ.get('YANDERE_THREADS','2'))
        options.log_severity_level=3
        options.add_session_config_entry('session.intra_op.allow_spinning','0')
        # A serialized model needs no directory from which to load external weight paths.
        self.net=ort.InferenceSession((folder/'model.onnx').read_bytes(),sess_options=options,providers=['CPUExecutionProvider'])
        self.inputs={t.name:t.type for t in self.net.get_inputs()}
        if ('input_ids' not in self.inputs or set(self.inputs)-{'input_ids','attention_mask','token_type_ids'}
            or set(self.inputs.values())-{'tensor(int64)','tensor(int32)'}):raise ValueError('Unexpected ONNX inputs')
        self.output=cfg.get('output',self.net.get_outputs()[0].name)
        if self.output not in {t.name for t in self.net.get_outputs()}:raise ValueError('Unknown output')
    def scan(self,text,purpose=''):
        if purpose:raise ValueError('Task context unsupported')
        enc=self.tokenizer.encode(text)
        if not 0<len(enc.ids)<=self.limit:raise ValueError('Token limit exceeded')
        source={'input_ids':enc.ids,'attention_mask':enc.attention_mask,'token_type_ids':enc.type_ids}
        tensors={name:np.asarray([source[name]],dtype=np.int64 if dtype=='tensor(int64)' else np.int32)
                 for name,dtype in self.inputs.items()}
        result=self.net.run([self.output],tensors)[0]
        if len(result)!=1 or not np.isfinite(result).all():raise ValueError('Bad model output')
        values=np.asarray(result[0],dtype=np.float64)
        answer=dict(**self.cfg,channel='internal',status='ok')
        if self.task=='embedding':
            if values.ndim!=1 or not 1<=len(values)<=8192:raise ValueError('Expected pooled embedding')
            return dict(answer,embedding=values.tolist())
        shape=(len(self.labels),) if self.task=='classification' else (len(enc.ids),len(self.labels))
        if values.shape!=shape:raise ValueError('Unexpected logits')
        if self.task=='classification':
            p=np.exp(values-values.max())
            return dict(answer,label=self.labels[int(p.argmax())],scores=dict(zip(self.labels,(p/p.sum()).tolist())))
        spans=[]
        last=None
        for (start,end),index in zip(enc.offsets,values.argmax(-1)):
            label=self.labels[int(index)]
            if start==end or label=='O':
                last=None
                continue
            if not 0<=start<end<=len(text):raise ValueError('Bad offsets')
            tag=label[2:] if label.startswith(('B-','I-')) else label
            if label.startswith('I-') and last==tag:spans[-1]['end']=end
            else:spans.append(dict(start=start,end=end,labels=[tag],range_type='span'))
            last=tag
        return dict(answer,unit='unicode_codepoint',findings=spans)
