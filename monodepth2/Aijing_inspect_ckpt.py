import torch

p = r"C:\Users\jeanl\OneDrive - Johns Hopkins\Documents\BMEcourse\MLDL\Proj\Coding\mono-uncertainty-master\weights\MS\Monodepth2-Repr\models\weights_19\depth.pth"
ckpt = torch.load(p, map_location="cpu")
print("type:", type(ckpt))

sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
print("num keys:", len(sd))

for k in list(sd.keys())[:80]:
    print(k)

print("\nContains 'uncert'?", any("uncert" in k.lower() for k in sd.keys()))