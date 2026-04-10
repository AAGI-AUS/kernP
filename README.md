# kernP

Kernel-based causal distributional testing for Python.

Implements backdoor-adjusted HSIC (bd-HSIC) for testing causal association, and doubly robust kernel statistics (DR-DATE, DR-DETT) for testing distributional treatment effects beyond mean shifts. Supports hierarchical/nested data.

## Installation

```bash
pip install kernP
```

## Quick Start

```python
import numpy as np
import kernp

rng = np.random.default_rng(42)
x = rng.normal(size=200)
y = x**2 + rng.normal(size=200, scale=0.3)

result = kernp.hsic_test(x, y, seed=1)
print(result)
```

## Key Functions

- `kernp.hsic_test()` — Independence testing (HSIC)
- `kernp.mmd_test()` — Two-sample testing (MMD)
- `kernp.bd_hsic_test()` — Causal association testing
- `kernp.dr_date_test()` — Distributional average treatment effect
- `kernp.dr_dett_test()` — Distributional effect on the treated
- `kernp.hierarchical_test()` — Tests for clustered/nested data

## License

MIT
