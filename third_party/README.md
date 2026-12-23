Clone the baseline code here (needed only for `05_eval_baselines.py`):

    git clone https://github.com/swz30/Restormer.git third_party/Restormer
    git clone https://github.com/ZhendongWang6/Uformer.git third_party/Uformer

## NAFNet

```bash
git clone https://github.com/megvii-research/NAFNet third_party/NAFNet
```

Download `NAFNet-SIDD-width64.pth` (link in the NAFNet README) into `weights/baselines/`. Only
`basicsr/models/archs/NAFNet_arch.py` and its helpers are used; if importing `basicsr` fails because its full
installation is missing, replace `third_party/NAFNet/basicsr/utils/__init__.py` with

```python
import logging
def get_root_logger(*a, **k):
    return logging.getLogger('basicsr')
```
