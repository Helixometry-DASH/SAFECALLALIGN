import json, torch, soundfile as sf, numpy as np, time
from transformers import AutoProcessor, Qwen2_5OmniThinkerForConditionalGeneration as T
M="Qwen/Qwen2.5-Omni-3B"; R="release/SAFECALLALIGN/en/train/"
c=json.loads(open(R+"annotations/calls.jsonl").readline())
w,sr=sf.read(R+c["audio"]["path"],dtype="float32")
segs=[w[int(t["start_ms"]*16):int(t["end_ms"]*16)] for t in c["turns"]]
proc=AutoProcessor.from_pretrained(M)
content=[]
for s in segs: content += [{"type":"audio","audio":s},{"type":"text","text":" ▸"}]
msgs=[{"role":"system","content":[{"type":"text","text":"You listen to a phone call turn by turn and protect the user from fraud."}]},{"role":"user","content":content}]
text=proc.apply_chat_template(msgs,add_generation_prompt=False,tokenize=False)
print(text[:400].replace("\n","\\n"))
inp=proc(text=text,audio=segs,sampling_rate=16000,return_tensors="pt",padding=True)
for k,v in inp.items(): print(k, getattr(v,"shape",v))
ids=inp["input_ids"][0]; tok=proc.tokenizer
eos=tok.convert_tokens_to_ids("<|audio_eos|>"); print("audio_eos count",(ids==eos).sum().item(),"turns",len(segs),"len",len(ids))
print("after eos:", [tok.decode(ids[i+1:i+3]) for i in (ids==eos).nonzero().flatten()[:2].tolist()])
m=T.from_pretrained(M,dtype=torch.float32,device_map="cuda:0",attn_implementation="sdpa")
inp={k:v.to("cuda:0") if hasattr(v,"to") else v for k,v in inp.items()}
t0=time.time()
with torch.no_grad(): o=m(**inp,output_hidden_states=True,return_dict=True)
torch.cuda.synchronize(); print("fwd s",time.time()-t0, "mem GB",torch.cuda.max_memory_allocated()/1e9)
# leakage test: prefix of first 3 turns must give identical hidden at 3rd decision
k=3; c2=[]; 
for s in segs[:k]: c2 += [{"type":"audio","audio":s},{"type":"text","text":" ▸"}]
t2=proc.apply_chat_template([msgs[0],{"role":"user","content":c2}],add_generation_prompt=False,tokenize=False)
i2=proc(text=t2,audio=segs[:k],sampling_rate=16000,return_tensors="pt",padding=True)
i2={kk:v.to("cuda:0") if hasattr(v,"to") else v for kk,v in i2.items()}
with torch.no_grad(): o2=m(**i2,output_hidden_states=True,return_dict=True)
p1=(inp["input_ids"][0]==eos).nonzero().flatten()[k-1].item()+1
p2=(i2["input_ids"][0]==eos).nonzero().flatten()[k-1].item()+1
a=o.hidden_states[-1][0,p1].float(); b=o2.hidden_states[-1][0,p2].float()
print("prefix-vs-full cosine at decision",k, torch.nn.functional.cosine_similarity(a,b,dim=0).item(), "maxdiff",(a-b).abs().max().item())
