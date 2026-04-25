# Execution Results for `CS560.py`

The script has successfully run entirely. It compared the ADADELTA optimizer algorithm (built from scratch) against SGD, Momentum, and ADAGRAD on the digits classficiation dataset.

## Final Summary 

| Method | Final Test Error |
|--------|------------------|
| SGD    | 3.06%              |
| Momentum | 1.67%              |
| ADAGRAD  | 1.39%              |
| ADADELTA | 1.94%              |

### Custom vs Built-in

| Implementation | Final Test Error |
|----------------|------------------|
| Custom ADADELTA (ours) | 1.94%    |
| PyTorch ADADELTA       | 1.94%    |

## Results Plot 

The script also generated a comprehensive visualization of the 4 experiments:

![Experiment Plots](/Users/tanishka/.gemini/antigravity/brain/dc951128-fc15-4b3c-82be-d0f956d7d14e/artifacts/adadelta_results.png)
