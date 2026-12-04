import sys, os, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
M = StepInModel(device="cuda:0", new_lora=False); M.m.eval()
for c in load_split("train")[:3]:
    segs = turn_segments(c)
    t0 = time.time(); A = M._inputs(segs); torch.cuda.synchronize(); ta = time.time() - t0
    t0 = time.time(); B = M._inputs_reference(segs); tb = time.time() - t0
    same_ids = torch.equal(A["input_ids"], B["input_ids"])
    L = A["feature_attention_mask"].sum(-1)
    fd = max(float((A["input_features"][i, :, :L[i]] - B["input_features"][i, :, :L[i]]).abs().max()) for i in range(len(segs)))
    with torch.no_grad():
        ha = M.m(**A, return_dict=True).logits[0]; hb = M.m(**B, return_dict=True).logits[0]
    pa, pb = M.decision_positions(A["input_ids"][0]), M.decision_positions(B["input_ids"][0])
    cos = torch.nn.functional.cosine_similarity(ha[pa].float(), hb[pb].float(), -1)
    print(f"{c['id']}: ids equal {same_ids}, max feature diff {fd:.2e}, z cosine min {cos.min().item():.5f}, prep {ta:.2f}s vs {tb:.2f}s")
