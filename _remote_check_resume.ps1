$ErrorActionPreference = "Continue"
$py = "C:\pinokio\api\latentsync15-numeric-5060-test\env\Scripts\python.exe"
$ckpt = "D:\AI_Experiments\feathertalk_oneclick\teachers\正墩老師\ckpt\last.pth"
& $py -c @"
import torch
p=r'$ckpt'
d=torch.load(p, map_location='cpu')
print('type', type(d))
if isinstance(d, dict):
  print('keys', list(d.keys())[:40])
  for k in ('epoch','epochs','global_step','step','iteration'):
    if k in d: print(k, d[k])
  if 'args' in d: print('args', d['args'])
  if 'meta' in d: print('meta', d['meta'])
"@
Write-Host "===RESUME_CODE==="
Select-String -Path D:\AI_Experiments\FeatherTalk\train.py -Pattern "resume|start_epoch|epoch" -Context 0,2 |
  Select-Object -First 50 |
  ForEach-Object { Write-Host $_.Line.Trim() }
