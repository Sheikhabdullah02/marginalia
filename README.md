# Marginalia: support vector machine kernels compared

What the kernel in a support vector machine really changes, shown on 178 wines from three growers.

![How four kernels divide the wines using two measurements](kernels.png)

## What it found

| Kernel | Two measurements | All 13 |
|---|---|---|
| Linear | 77.6% | 96.3% |
| RBF | **81.1%** | **98.1%** |
| Polynomial | 72.8% | 95.9% |
| Sigmoid | 76.4% | 97.4% |

More measurements helped far more than a better kernel. With all 13, the kernels are within about two points of each other.

The two RBF settings matter more than its name. Too small a `C` and it calls every wine the same; too large a `gamma` and it draws an island around each bottle:

![RBF with different settings of C and gamma](c-and-gamma.png)

## Run it

```bash
pip install -r requirements.txt
```

```bash
python marginalia.py
```

## Test it

```bash
python -m unittest
```

## Limits

- Scores are averages over 100 train and test splits, and the splits differ by 2 to 7 points. The kernels are too close to rank on all 13 measurements.
- 178 wines from three growers is a small and easy dataset, included with scikit-learn. Other data may favour another kernel.
